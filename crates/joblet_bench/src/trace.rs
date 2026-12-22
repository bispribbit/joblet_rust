// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! A random but deterministic run of the whole public API on one thread. `cpp_reference/trace.cpp` does the same with
//! the C++ library, so the two programs print the same hashes when the two trees make the same decisions.

#![expect(
    unsafe_code,
    reason = "adds are unsafe: the joblets live in a vector that outlives the tree"
)]

use core::ptr::NonNull;

use joblet::{
    BoostContext, IdleMask, IdleWake, IdleWakeMode, Joblet, JobletPtr, MultiDomain, NoIdleWake,
    SingleDomain, SingleSubtree, ThreadContext, Tree, TreeSettings, tree_settings,
};

/// A xorshift generator, which gives the C++ side the same numbers.
struct Random(u32);

impl Random {
    const fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    const fn below(&mut self, end: u32) -> u32 {
        self.next() % end
    }

    fn next_u64(&mut self) -> u64 {
        let high = u64::from(self.next());
        (high << 32) | u64::from(self.next())
    }
}

/// A hash of all the results so far, which depends on their order.
struct Hash(u64);

impl Hash {
    const fn add(&mut self, value: u64) {
        self.0 = (self.0 ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 ^= self.0 >> 29;
    }
}

/// What the trace needs to know about a kind of handle.
trait TraceHandle: Copy {
    const HAS_TAG: bool;
    fn make(joblet: NonNull<Joblet>, tag: u32) -> Self;
    fn split(self) -> (NonNull<Joblet>, u32);
}

impl TraceHandle for NonNull<Joblet> {
    const HAS_TAG: bool = false;

    fn make(joblet: NonNull<Joblet>, _tag: u32) -> Self {
        joblet
    }

    fn split(self) -> (NonNull<Joblet>, u32) {
        (self, 0)
    }
}

impl TraceHandle for JobletPtr {
    const HAS_TAG: bool = true;

    fn make(joblet: NonNull<Joblet>, tag: u32) -> Self {
        Self::new(joblet, tag)
    }

    fn split(self) -> (NonNull<Joblet>, u32) {
        (self.joblet(), self.tag())
    }
}

/// The value of what an add returns.
trait TraceAddResult {
    fn value(self) -> u64;
}

impl TraceAddResult for () {
    fn value(self) -> u64 {
        0
    }
}

impl TraceAddResult for IdleMask {
    fn value(self) -> u64 {
        self.0
    }
}

/// The calls that only a tree with idle wakes has.
trait TraceIdle: IdleWakeMode<AddResult: TraceAddResult> {
    fn call<const N: usize, S: TreeSettings<IdleWake = Self>>(
        tree: &Tree<N, S>,
        context: &ThreadContext<'_, N, S>,
        random: &mut Random,
    ) -> u64;
}

impl TraceIdle for NoIdleWake {
    fn call<const N: usize, S: TreeSettings<IdleWake = Self>>(
        _tree: &Tree<N, S>,
        _context: &ThreadContext<'_, N, S>,
        _random: &mut Random,
    ) -> u64 {
        0
    }
}

impl TraceIdle for IdleWake {
    fn call<const N: usize, S: TreeSettings<IdleWake = Self>>(
        tree: &Tree<N, S>,
        context: &ThreadContext<'_, N, S>,
        random: &mut Random,
    ) -> u64 {
        match random.below(4) {
            0 | 1 => {
                tree.announce_idle(context);
                1
            }
            2 => u64::from(tree.cancel_idle(context)),
            _ => {
                let preferred_mask = random.next_u64();
                let eligible_mask = random.next_u64() | 1;
                let claimed =
                    tree.claim_idle_worker(tree.idle_mask(), preferred_mask, eligible_mask);

                u64::from(claimed.unwrap_or(u32::MAX))
            }
        }
    }
}

struct Trace<'pool> {
    random: Random,
    hash: Hash,
    pool: &'pool [Joblet],
    free: Vec<u32>,
    num_added: u64,
    max_spilled: u32,
}

impl Trace<'_> {
    fn take<H: TraceHandle>(&mut self) -> Option<H> {
        let index = self.free.pop()?;
        let tag = if H::HAS_TAG { self.random.below(8) } else { 0 };

        self.num_added += 1;
        Some(H::make(NonNull::from(self.pool.get(index as usize)?), tag))
    }

    fn put_back<H: TraceHandle>(&mut self, handle: Option<H>) {
        let Some(handle) = handle else {
            self.hash.add(u64::MAX);
            return;
        };

        let (joblet, tag) = handle.split();
        let offset = joblet.as_ptr().addr() - self.pool.as_ptr().addr();
        let index = (offset / size_of::<Joblet>()) as u32;

        self.hash.add(u64::from(index) << 3 | u64::from(tag));
        self.free.push(index);
    }

    fn add_stats<const N: usize, S: TreeSettings>(
        &mut self,
        tree: &Tree<N, S>,
        contexts: &mut [ThreadContext<'_, N, S>],
    ) {
        for context in contexts {
            context.flush();
        }

        let stats = tree.stats();

        for num_joblets in stats.num_joblets {
            self.hash.add(u64::from(num_joblets));
        }

        self.hash.add(u64::from(stats.num_total_joblets));
        self.hash.add(u64::from(stats.num_spilled_joblets));
        self.hash.add(u64::from(stats.num_free_entries));
        self.max_spilled = self.max_spilled.max(stats.num_spilled_joblets);
    }
}

/// Boosts, for the trees that have three priorities or more.
type Boost<'tree, const N: usize, S> = fn(&'tree Tree<N, S>) -> Box<dyn FnMut(u32) -> u32 + 'tree>;

fn boost_with<const N: usize, S: TreeSettings>(
    tree: &Tree<N, S>,
) -> Box<dyn FnMut(u32) -> u32 + '_> {
    let mut context = BoostContext::new(tree);

    Box::new(move |num_joblets| tree.boost_n(&mut context, num_joblets))
}

fn no_boost<const N: usize, S: TreeSettings>(
    _tree: &Tree<N, S>,
) -> Box<dyn FnMut(u32) -> u32 + '_> {
    Box::new(|_num_joblets| 0)
}

struct Run<'filter> {
    name: &'static str,
    num_contexts: u32,
    num_operations: u32,
    filter: &'filter str,
    every: u32,
}

fn run_tree<const N: usize, S>(run: &Run<'_>, tree: Option<Tree<N, S>>, boost: Boost<'_, N, S>)
where
    S: TreeSettings<Handle: TraceHandle, IdleWake: TraceIdle>,
{
    if !run.filter.is_empty() && run.filter != run.name {
        return;
    }

    let Some(tree) = tree else {
        println!("{} is not valid", run.name);
        return;
    };

    // The tree is leaked: the closure of the boosts borrows it for as long as the function pointer says.
    let tree: &'static Tree<N, S> = Box::leak(Box::new(tree));
    // SAFETY: only the lifetime in the argument of the function pointer changes, and `tree` outlives all of them.
    let boost: Boost<'static, N, S> = unsafe { core::mem::transmute(boost) };
    let mut boost_n = boost(tree);

    // More joblets than entries, so that the tree spills
    let num_joblets = tree.capacity() + tree.capacity() / 3 + 8;
    let pool: Vec<Joblet> = (0..num_joblets).map(|_| Joblet::new()).collect();

    let mut trace = Trace {
        random: Random(0x9E37_79B9),
        hash: Hash(0),
        pool: &pool,
        free: (0..num_joblets).collect(),
        num_added: 0,
        max_spilled: 0,
    };

    let mut contexts: Vec<ThreadContext<'_, N, S>> = (0..run.num_contexts)
        .map(|index| ThreadContext::with_subtree(tree, index * 3 % tree.num_subtrees()))
        .collect();

    let phase_length = run.num_operations / 12;
    let num_priorities = N as u32;

    for operation in 0..run.num_operations {
        let add_percentage = match operation / phase_length % 4 {
            0 => 80,
            1 | 3 => 50,
            _ => 10,
        };

        let context_index = trace.random.below(run.num_contexts);
        let choice = trace.random.below(100);

        let Some(context) = contexts.get_mut(context_index as usize) else {
            return;
        };

        if choice < add_percentage {
            let priority = trace.random.below(num_priorities);

            if choice.is_multiple_of(8) {
                let count = trace.random.below(100);
                let batch: Vec<S::Handle> = (0..count).map_while(|_| trace.take()).collect();

                // SAFETY: the joblets are in no tree, and in the pool until the end.
                let result = unsafe { tree.add_batch(context, &batch, priority) };
                trace.hash.add(result.value());
            } else if let Some(joblet) = trace.take() {
                // SAFETY: as above.
                let result = unsafe { tree.add(context, joblet, priority) };
                trace.hash.add(result.value());
            }
        } else {
            match trace.random.below(24) {
                0..=2 => {
                    let priority_mask = trace.random.next();
                    let steal_mask = trace.random.next_u64() & trace.random.next_u64();
                    let handle = tree.try_remove_masked(context, priority_mask, steal_mask);
                    trace.put_back(handle);
                }
                3 => {
                    let priority_mask = trace.random.next();
                    let steal_mask = trace.random.next_u64();
                    let handle = tree.try_remove_final(context, priority_mask, steal_mask);
                    trace.put_back(handle);
                }
                4 => {
                    let num_boosted = boost_n(trace.random.below(40));
                    trace.hash.add(u64::from(num_boosted));
                }
                5 => {
                    let priority_mask = trace.random.next();
                    let priority = trace.random.below(num_priorities + 1);
                    trace.hash.add(
                        u64::from(tree.contains(priority_mask))
                            | u64::from(tree.is_empty()) << 1
                            | u64::from(tree.contains_below(priority)) << 2,
                    );
                }
                6 => context.flush(),
                7 => {
                    let value = S::IdleWake::call(tree, context, &mut trace.random);
                    trace.hash.add(value);
                }
                _ => {
                    let handle = tree.try_remove(context);
                    trace.put_back(handle);
                }
            }
        }

        if operation % (phase_length / 2) == 0 {
            trace.add_stats(tree, &mut contexts);
        }

        if run.every != 0 && operation % run.every == 0 {
            println!("{operation} {:016x}", trace.hash.0);
        }
    }

    if let Some(context) = contexts.first_mut() {
        while let Some(handle) = tree.try_remove(context) {
            trace.put_back(Some(handle));
        }
    }

    trace.add_stats(tree, &mut contexts);

    print!(
        "{} {:016x} added {} spilled {}",
        run.name, trace.hash.0, trace.num_added, trace.max_spilled
    );

    #[cfg(feature = "stats")]
    {
        let cascades = tree.cascade_stats();
        print!(
            " evicted {} cascades {} {} {} {}",
            tree.stats().num_evictions,
            cascades.num_publish_to_subtree,
            cascades.num_publish_to_root,
            cascades.num_clear_to_subtree,
            cascades.num_clear_to_root
        );
    }

    println!();
}

tree_settings! {
    struct Default {}
}
tree_settings! {
    struct Flipped {
        const FREE_ENTRY_RELEASE_CACHE: bool = false;
        const FREE_ENTRY_CACHE_BY_POINTER: bool = true;
        const DEFER_CACHED_LEAF_CLEAR: bool = false;
        const SPLIT_DRAIN: bool = false;
        const RELAXED_PRIORITY_WALK: bool = true;
        const BOOST_SPILLED_FIRST_PERIOD: u32 = 1;
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 16;
    }
}
tree_settings! {
    struct ByPointer {
        const FREE_ENTRY_CACHE_BY_POINTER: bool = true;
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 2;
        const NUM_JOBLETS_PER_LEAF_NODE: u32 = 32;
    }
}
tree_settings! {
    struct Small {
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 4;
        const NUM_JOBLETS_PER_LEAF_NODE: u32 = 8;
    }
}
tree_settings! {
    struct Tiny {
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 1;
        const NUM_JOBLETS_PER_LEAF_NODE: u32 = 1;
    }
}
tree_settings! {
    struct Starved {
        type Handle = JobletPtr;
        const STARVED_REMOVAL_PERIOD: u32 = 3;
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 4;
        const NUM_JOBLETS_PER_LEAF_NODE: u32 = 8;
    }
}
tree_settings! {
    struct Idle {
        type Topology = SingleDomain;
        type Handle = JobletPtr;
        type IdleWake = IdleWake;
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 4;
        const NUM_JOBLETS_PER_LEAF_NODE: u32 = 16;
    }
}
tree_settings! {
    struct Single {
        type Topology = SingleSubtree;
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 8;
        const NUM_JOBLETS_PER_LEAF_NODE: u32 = 16;
    }
}
tree_settings! {
    struct SingleStarvedIdle {
        type Topology = SingleSubtree;
        type Handle = JobletPtr;
        type IdleWake = IdleWake;
        const STARVED_REMOVAL_PERIOD: u32 = 4;
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 8;
        const NUM_JOBLETS_PER_LEAF_NODE: u32 = 8;
    }
}
tree_settings! {
    struct Domains {
        type Topology = MultiDomain;
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 4;
        const NUM_JOBLETS_PER_LEAF_NODE: u32 = 8;
    }
}
tree_settings! {
    struct DomainsStarvedIdle {
        type Topology = MultiDomain;
        type Handle = JobletPtr;
        type IdleWake = IdleWake;
        const STARVED_REMOVAL_PERIOD: u32 = 5;
        const SPLIT_DRAIN: bool = false;
        const DEFER_CACHED_LEAF_CLEAR: bool = false;
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 2;
        const NUM_JOBLETS_PER_LEAF_NODE: u32 = 8;
    }
}

/// Runs the kind of tree called `filter`, or all of them.
pub fn run(filter: &str, every: u32) {
    let run = |name, num_contexts, num_operations| Run {
        name,
        num_contexts,
        num_operations,
        filter,
        every,
    };

    run_tree::<4, Default>(&run("default_4", 5, 600_000), Tree::new(4), boost_with);
    run_tree::<1, Default>(&run("default_1", 3, 300_000), Tree::new(2), no_boost);
    run_tree::<15, Default>(&run("default_15", 3, 300_000), Tree::new(2), boost_with);
    run_tree::<4, Flipped>(&run("flipped_4", 5, 400_000), Tree::new(4), boost_with);
    run_tree::<3, ByPointer>(&run("by_pointer_3", 7, 300_000), Tree::new(64), boost_with);
    run_tree::<4, Small>(&run("small_4", 6, 300_000), Tree::new(5), boost_with);
    run_tree::<2, Small>(&run("small_2", 6, 300_000), Tree::new(5), no_boost);
    run_tree::<5, Tiny>(&run("tiny_5", 4, 300_000), Tree::new(3), boost_with);
    run_tree::<4, Starved>(&run("starved_4", 6, 300_000), Tree::new(5), boost_with);
    run_tree::<8, Starved>(&run("starved_8", 6, 300_000), Tree::new(5), boost_with);
    run_tree::<4, Idle>(&run("idle_4", 6, 300_000), Tree::new(7), boost_with);
    run_tree::<4, Single>(&run("single_4", 3, 300_000), Tree::new(1), boost_with);
    run_tree::<5, SingleStarvedIdle>(
        &run("single_starved_idle_5", 3, 300_000),
        Tree::new(9),
        boost_with,
    );
    run_tree::<4, Domains>(
        &run("domains_4", 6, 300_000),
        Tree::with_domains(&[3, 1, 4, 2]),
        boost_with,
    );
    run_tree::<4, Domains>(
        &run("domains_uniform_4", 9, 600_000),
        Tree::new(130),
        boost_with,
    );
    run_tree::<4, DomainsStarvedIdle>(
        &run("domains_starved_idle_4", 8, 300_000),
        Tree::with_domains(&[2, 5, 1, 3]),
        boost_with,
    );
}
