//! Port of `tests/sources/test_joblet_tree_single_subtree.cpp`.
//!
//! A tree with the topology [`SingleSubtree`] has no root level, and every context shares its one subtree.
//!
//! Not ported: a context for an invalid tree, because [`Tree::new`] returns `None` instead of one, and the size of a
//! tree of 0 subtrees, because [`Tree::size_in`] panics on it.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::indexing_slicing,
    clippy::missing_assert_message,
    clippy::unwrap_used,
    reason = "generic test bodies, like the #[test] functions that these lints leave alone: a panic fails the test"
)]

mod common;

use core::mem::MaybeUninit;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use common::{
    Joblets, NUM_PRIORITIES, NUM_TEST_JOBLETS, TestTree, add, add_batch, flushed_stats,
    num_accounted_entries,
};
use joblet::{
    BoostContext, IdleMask, IdleWake, Joblet, JobletPtr, NoIdleWake, SingleSubtree, ThreadContext,
    Tree, TreeSettings, tree_settings,
};

/// Settings with one subtree, without tags and idle wakes.
trait SingleSettings:
    TreeSettings<Topology = SingleSubtree, Handle = NonNull<Joblet>, IdleWake = NoIdleWake>
{
}

impl<S> SingleSettings for S where
    S: TreeSettings<Topology = SingleSubtree, Handle = NonNull<Joblet>, IdleWake = NoIdleWake>
{
}

/// Declares settings with the defaults, and the same settings with every option flipped.
macro_rules! settings_and_flipped {
    ($name:ident, $flipped:ident { $($body:tt)* }) => {
        tree_settings! {
            struct $name { $($body)* }
        }
        tree_settings! {
            struct $flipped {
                $($body)*
                const FREE_ENTRY_RELEASE_CACHE: bool = false;
                const FREE_ENTRY_CACHE_BY_POINTER: bool =
                    !<common::Defaults as TreeSettings>::FREE_ENTRY_CACHE_BY_POINTER;
                const DEFER_CACHED_LEAF_CLEAR: bool = false;
                const SPLIT_DRAIN: bool = false;
                const RELAXED_PRIORITY_WALK: bool =
                    !<common::Defaults as TreeSettings>::RELAXED_PRIORITY_WALK;
                const CONTEXT_VALIDATION: joblet::ContextValidation =
                    <common::NoValidateContext as TreeSettings>::CONTEXT_VALIDATION;
            }
        }
    };
}

settings_and_flipped! {
    Single, SingleFlipped {
        type Topology = SingleSubtree;
    }
}

// Two leaves, so that a few joblets fill the tree.
settings_and_flipped! {
    Small, SmallFlipped {
        type Topology = SingleSubtree;
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 2;
    }
}

settings_and_flipped! {
    Starved, StarvedFlipped {
        type Topology = SingleSubtree;
        const STARVED_REMOVAL_PERIOD: u32 = 4;
    }
}

settings_and_flipped! {
    Tagged, TaggedFlipped {
        type Topology = SingleSubtree;
        type Handle = JobletPtr;
    }
}

settings_and_flipped! {
    Idle, IdleFlipped {
        type Topology = SingleSubtree;
        type IdleWake = IdleWake;
    }
}

/// Runs every `fn name<S>()` with the default settings and with the flipped ones.
macro_rules! settings_tests {
    ([$defaults:ident, $flipped:ident] $($name:ident),* $(,)?) => {
        $(
            mod $name {
                #[test]
                fn defaults() {
                    super::$name::<super::$defaults>();
                }

                #[test]
                fn flipped() {
                    super::$name::<super::$flipped>();
                }
            }
        )*
    };
}

settings_tests! {
    [Single, SingleFlipped]
    builds_one_subtree_whatever_the_count,
    removes_in_priority_order_with_aliased_contexts,
    takes_a_batch_and_hands_every_joblet_back,
    ignores_the_steal_mask_of_a_masked_removal,
    misses_no_work_when_no_other_call_runs,
}

settings_tests! {
    [Small, SmallFlipped]
    evicts_and_spills_when_full_and_hands_every_joblet_back,
    takes_spilled_work_in_a_masked_removal,
    answers_contains_below_from_its_subtree_and_its_spill_counts,
    raises_resident_and_spilled_joblets_with_boost_n,
    hands_every_joblet_back_under_concurrent_adds_and_removals,
}

settings_tests! {
    [Starved, StarvedFlipped]
    serves_a_starved_priority,
}

settings_tests! {
    [Tagged, TaggedFlipped]
    keeps_the_tags,
}

settings_tests! {
    [Idle, IdleFlipped]
    returns_its_idle_bit_to_an_add,
}

type SingleTree<S> = Tree<NUM_PRIORITIES, S>;
type SingleContext<'tree, S> = ThreadContext<'tree, NUM_PRIORITIES, S>;

const _: () = {
    type DefaultTree = TestTree<common::Defaults>;

    assert!(SingleTree::<Single>::MAX_SUBTREES == 1);
    assert!(size_of::<SingleTree<Single>>().is_multiple_of(SingleTree::<Single>::BUFFER_ALIGNMENT));
    assert!(SingleTree::<Single>::size_in(1) < DefaultTree::size_in(1));
    assert!(SingleTree::<Single>::size_in(1) == SingleTree::<Single>::size_in(64));
};

/// Calls `remove` until it returned `num_joblets` joblets, or until it missed 16 times.
///
/// A removal is best effort: it misses when it finds the trace of work that is gone.
fn remove_all<T>(num_joblets: u32, mut remove: impl FnMut() -> Option<T>) -> Vec<T> {
    let mut removed = Vec::new();
    let mut num_misses = 0;

    while removed.len() < num_joblets as usize && num_misses < 16 {
        match remove() {
            Some(joblet) => removed.push(joblet),
            None => num_misses += 1,
        }
    }

    removed
}

/// Checks that the tree is empty, and that every entry came back.
fn assert_recovered<S: SingleSettings>(
    tree: &SingleTree<S>,
    contexts: &mut [SingleContext<'_, S>],
) {
    let stats = flushed_stats(tree, &mut contexts.iter_mut().collect::<Vec<_>>());

    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

/// A small xorshift generator: the tests only need a mix that repeats.
struct Random(u64);

impl Random {
    /// Returns a number below `bound`.
    const fn below(&mut self, bound: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 32) % bound as u64) as u32
    }
}

fn builds_one_subtree_whatever_the_count<S: SingleSettings>() {
    const NUM_JOBLETS: u32 = 100;

    for num_subtrees in [1, 8] {
        let tree = SingleTree::<S>::new(num_subtrees).unwrap();
        let stats = tree.stats();

        assert_eq!(stats.num_subtrees, 1);
        assert_eq!(
            stats.num_free_entries,
            SingleTree::<S>::NUM_JOBLETS_PER_SUBTREE
        );
    }

    assert!(SingleTree::<S>::new(0).is_none());

    // Two trees after another in the same buffer: the second one must not see anything of the first.
    let size = SingleTree::<S>::size_in(4);
    let alignment = SingleTree::<S>::BUFFER_ALIGNMENT;
    let mut buffer = vec![MaybeUninit::uninit(); size + alignment];
    let start = buffer.as_ptr().align_offset(alignment);
    let buffer = &mut buffer[start..start + size];

    for _ in 0..2 {
        let joblets = Joblets::new(NUM_JOBLETS);
        let tree = SingleTree::<S>::new_in(buffer, 4).unwrap();

        let stats = tree.stats();
        assert_eq!(stats.num_subtrees, 1);
        assert_eq!(stats.num_total_joblets, 0);

        let mut context = SingleContext::new(&tree);

        for index in 0..NUM_JOBLETS {
            add(&tree, &mut context, joblets.get(index), 2);
        }

        let num_removed = core::iter::from_fn(|| tree.try_remove(&mut context)).count();
        assert_eq!(num_removed, NUM_JOBLETS as usize);
    }
}

fn removes_in_priority_order_with_aliased_contexts<S: SingleSettings>() {
    let mut random = Random(7);
    let priorities: Vec<_> = (0..NUM_TEST_JOBLETS)
        .map(|_| random.below(NUM_PRIORITIES as u32))
        .collect();

    let joblets = Joblets::new(NUM_TEST_JOBLETS);
    let tree = SingleTree::<S>::new(1).unwrap();

    // They share the subtree, and each one scans it from a lane of its own.
    let mut contexts = [(); 5].map(|()| SingleContext::new(&tree));
    let num_contexts = contexts.len();

    for (index, &priority) in (0..).zip(&priorities) {
        let context = &mut contexts[index as usize % num_contexts];
        add(&tree, context, joblets.get(index), priority);
    }

    let removed: Vec<_> = (0..priorities.len())
        .map(|step| {
            let joblet = tree.try_remove(&mut contexts[step % num_contexts]);
            let joblet = joblet.expect("nobody else removes joblets");
            priorities[joblets.index_of(joblet) as usize]
        })
        .collect();
    assert!(removed.is_sorted());

    for context in &mut contexts {
        assert_eq!(tree.try_remove(context), None);
    }

    assert_recovered(&tree, &mut contexts);
}

fn takes_a_batch_and_hands_every_joblet_back<S: SingleSettings>() {
    // Batches in one leaf, over several leaves, and past the capacity of the subtree.
    let batch_sizes = [
        1,
        7,
        64,
        200,
        SingleTree::<S>::NUM_JOBLETS_PER_SUBTREE + 300,
    ];

    let joblets = batch_sizes.map(Joblets::new);
    let tree = SingleTree::<S>::new(1).unwrap();
    let mut context = SingleContext::new(&tree);

    for joblets in &joblets {
        let batch: Vec<_> = (0..joblets.len()).map(|index| joblets.get(index)).collect();
        add_batch(&tree, &mut context, &batch, 1);

        let mut removed: Vec<_> = core::iter::from_fn(|| tree.try_remove(&mut context)).collect();
        removed.sort_unstable();
        assert_eq!(removed, batch);
    }

    assert_recovered(&tree, &mut [context]);
}

fn evicts_and_spills_when_full_and_hands_every_joblet_back<S: SingleSettings>() {
    let capacity = SingleTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    // Low work fills the tree, and the more important work after it evicts and spills.
    let priority_of = |index| if index < capacity { 3 } else { index % 3 };

    let joblets = Joblets::new(capacity * 4);
    let tree = SingleTree::<S>::new(1).unwrap();
    let mut contexts = [(); 3].map(|()| SingleContext::new(&tree));
    let num_contexts = contexts.len();

    for index in 0..joblets.len() {
        let context = &mut contexts[index as usize % num_contexts];
        add(&tree, context, joblets.get(index), priority_of(index));
    }

    let stats = flushed_stats(&tree, &mut contexts.iter_mut().collect::<Vec<_>>());
    assert_eq!(stats.num_total_joblets, joblets.len());
    assert_ne!(stats.num_spilled_joblets, 0);
    assert_eq!(num_accounted_entries(&stats), capacity);

    // The order of the spilled joblets is not promised, so this only counts what comes back.
    let mut step = 0;
    let removed = remove_all(joblets.len(), || {
        let joblet = tree.try_remove(&mut contexts[step % num_contexts]);
        step += usize::from(joblet.is_some());
        joblet
    });
    assert_eq!(removed.len(), joblets.len() as usize);

    let num_low = removed
        .into_iter()
        .filter(|&joblet| priority_of(joblets.index_of(joblet)) == 3)
        .count();
    assert_eq!(num_low, capacity as usize);

    assert_recovered(&tree, &mut contexts);
}

fn ignores_the_steal_mask_of_a_masked_removal<S: SingleSettings>() {
    let priority_of = |index| index % 2 + 1;

    let joblets = Joblets::new(8);
    let tree = SingleTree::<S>::new(1).unwrap();
    let mut adder = SingleContext::new(&tree);
    let mut taker = SingleContext::new(&tree);

    for index in 0..joblets.len() {
        add(&tree, &mut adder, joblets.get(index), priority_of(index));
    }

    let mut take = |priority_mask, steal_mask| {
        tree.try_remove_masked(&mut taker, priority_mask, steal_mask)
            .map(|joblet| priority_of(joblets.index_of(joblet)))
    };

    // The priority mask still counts.
    assert_eq!(take(1 << 0, 0), None);
    assert_eq!(take(1 << 3, 0), None);

    // Every context owns the subtree, which a steal mask of 0 leaves.
    for _ in 0..4 {
        assert_eq!(take(1 << 2, 0), Some(2));
    }
    assert_eq!(take(1 << 2, 0), None);

    for _ in 0..4 {
        assert_eq!(take(u32::MAX, SingleTree::<S>::ALL_SUBTREES_MASK), Some(1));
    }
    assert_eq!(take(u32::MAX, 0), None);
}

fn takes_spilled_work_in_a_masked_removal<S: SingleSettings>() {
    let joblets = Joblets::new(SingleTree::<S>::NUM_JOBLETS_PER_SUBTREE * 2);
    let tree = SingleTree::<S>::new(1).unwrap();
    let mut context = SingleContext::new(&tree);

    for index in 0..joblets.len() {
        add(&tree, &mut context, joblets.get(index), 1);
    }
    assert_ne!(tree.stats().num_spilled_joblets, 0);

    let removed = remove_all(joblets.len(), || {
        tree.try_remove_masked(&mut context, 1 << 1, 0)
    });
    assert_eq!(removed.len(), joblets.len() as usize);

    assert_recovered(&tree, &mut [context]);
}

fn answers_contains_below_from_its_subtree_and_its_spill_counts<S: SingleSettings>() {
    let joblets = Joblets::new(SingleTree::<S>::NUM_JOBLETS_PER_SUBTREE + 8);
    let tree = SingleTree::<S>::new(1).unwrap();
    let mut context = SingleContext::new(&tree);

    assert!(!tree.contains_below(3));

    let resident = joblets.get(0);
    add(&tree, &mut context, resident, 1);

    assert!(!tree.contains_below(0));
    assert!(!tree.contains_below(1));
    assert!(tree.contains_below(2));
    assert!(tree.contains_below(3));

    // A set bit may outlive its work until a removal misses.
    assert_eq!(tree.try_remove(&mut context), Some(resident));
    assert_eq!(tree.try_remove(&mut context), None);
    assert!(!tree.contains_below(3));

    for index in 0..joblets.len() {
        add(&tree, &mut context, joblets.get(index), 0);
    }
    assert_ne!(tree.stats().num_spilled_joblets, 0);
    assert!(tree.contains_below(1));

    let num_removed = core::iter::from_fn(|| tree.try_remove(&mut context)).count();
    assert_eq!(num_removed, joblets.len() as usize);
    assert!(!tree.contains_below(1));
}

fn raises_resident_and_spilled_joblets_with_boost_n<S: SingleSettings>() {
    let num_low = SingleTree::<S>::NUM_JOBLETS_PER_SUBTREE * 2;

    let joblets = Joblets::new(num_low + 1);
    let urgent = joblets.get(num_low);
    let tree = SingleTree::<S>::new(1).unwrap();
    let mut context = SingleContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    // A boost only raises work that waits behind more important work.
    add(&tree, &mut context, urgent, 0);

    for index in 0..num_low {
        add(&tree, &mut context, joblets.get(index), 3);
    }
    assert_ne!(tree.stats().num_spilled_joblets, 0);

    for _ in 0..64 {
        if tree.stats().num_joblets[3] == 0 {
            break;
        }

        tree.boost_n(&mut boost_context, num_low);
    }

    // A later boost can raise a joblet for the second time.
    let stats = tree.stats();
    assert_eq!(stats.num_joblets[0], 1);
    assert_eq!(stats.num_joblets[1] + stats.num_joblets[2], num_low);
    assert_eq!(stats.num_joblets[3], 0);
    assert_eq!(stats.num_total_joblets, num_low + 1);

    assert_eq!(tree.try_remove(&mut context), Some(urgent));

    let removed = remove_all(num_low, || tree.try_remove(&mut context));
    assert_eq!(removed.len(), num_low as usize);
}

fn serves_a_starved_priority<S: SingleSettings>() {
    let joblets = Joblets::new(400);
    let tree = SingleTree::<S>::new(1).unwrap();
    let mut context = SingleContext::new(&tree);

    // Half of the work at priority 1, and half at priority 3, which every fourth removal serves.
    for index in 0..joblets.len() {
        let priority = if index < 200 { 1 } else { 3 };
        add(&tree, &mut context, joblets.get(index), priority);
    }

    let num_starved = (0..100)
        .map(|_| tree.try_remove(&mut context).unwrap())
        .filter(|&joblet| joblets.index_of(joblet) >= 200)
        .count();
    assert!(num_starved >= 20);

    let num_left = core::iter::from_fn(|| tree.try_remove(&mut context)).count();
    assert_eq!(num_left, 300);
}

fn keeps_the_tags<S>()
where
    S: TreeSettings<Topology = SingleSubtree, Handle = JobletPtr, IdleWake = NoIdleWake>,
{
    let joblets = Joblets::new(300);
    let tree = SingleTree::<S>::new(1).unwrap();
    let mut context = SingleContext::new(&tree);

    for index in 0..joblets.len() {
        let joblet = JobletPtr::new(joblets.get(index), index % 8);
        add(&tree, &mut context, joblet, index % 4);
    }

    let mut num_removed = 0;

    while let Some(joblet) = tree.try_remove(&mut context) {
        assert_eq!(joblet.tag(), joblets.index_of(joblet.joblet()) % 8);
        num_removed += 1;
    }

    assert_eq!(num_removed, joblets.len());
}

fn returns_its_idle_bit_to_an_add<S>()
where
    S: TreeSettings<Topology = SingleSubtree, Handle = NonNull<Joblet>, IdleWake = IdleWake>,
{
    let joblets = Joblets::new(1);
    let joblet = joblets.get(0);
    let tree = SingleTree::<S>::new(1).unwrap();
    let mut worker = SingleContext::new(&tree);
    let mut producer = SingleContext::new(&tree);

    assert_eq!(add(&tree, &mut producer, joblet, 0), IdleMask(0));
    assert_eq!(tree.try_remove(&mut worker), Some(joblet));

    tree.announce_idle(&worker);
    assert_eq!(tree.try_remove(&mut worker), None);

    let idle_mask = add(&tree, &mut producer, joblet, 1);
    assert_eq!(idle_mask, IdleMask(1));
    assert_eq!(tree.claim_idle_worker(idle_mask, 0, u64::MAX), Some(0));

    assert_eq!(tree.try_remove(&mut worker), Some(joblet));
}

/// A removal that overlaps no other call must find a joblet whenever there is one.
///
/// The contexts leave stale bits behind for each other, and a miss on one priority has to go on to the next ones.
fn misses_no_work_when_no_other_call_runs<S: SingleSettings>() {
    const NUM_STEPS: u32 = 200_000;

    let capacity = SingleTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(capacity + capacity / 4);
    let tree = SingleTree::<S>::new(1).unwrap();
    let mut contexts = [(); 5].map(|()| SingleContext::new(&tree));

    let mut random = Random(3);
    let mut free_joblets: Vec<_> = (0..joblets.len()).collect();
    let mut missed_steps = Vec::new();

    // The tree fills up to a random target, and drains down to nothing: mostly a few joblets, and sometimes all.
    let mut is_filling = true;
    let mut target = 1;

    for step in 0..NUM_STEPS {
        let num_in_tree = joblets.len() - free_joblets.len() as u32;

        if num_in_tree >= target {
            is_filling = false;
        } else if num_in_tree == 0 {
            is_filling = true;
            target = match random.below(8) {
                0 => joblets.len(),
                1..4 => 1 + random.below(64),
                _ => 1 + random.below(2048),
            };
        }

        let context = &mut contexts[random.below(5) as usize];
        let is_add = (random.below(4) != 0) == is_filling;

        if is_add && let Some(index) = free_joblets.pop() {
            let priority = random.below(NUM_PRIORITIES as u32);
            add(&tree, context, joblets.get(index), priority);
        } else if let Some(joblet) = tree.try_remove(context) {
            free_joblets.push(joblets.index_of(joblet));
        } else if num_in_tree != 0 {
            missed_steps.push(step);
        }
    }

    for context in &mut contexts {
        while let Some(joblet) = tree.try_remove(context) {
            free_joblets.push(joblets.index_of(joblet));
        }
    }

    assert_eq!(missed_steps, []);
    assert_eq!(free_joblets.len(), joblets.len() as usize);
    assert_recovered(&tree, &mut contexts);
}

/// Sets the flag when the thread that holds it panics, so that the others stop to wait for its removals.
struct AbortOnPanic<'a>(&'a AtomicBool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// Four threads add and remove past the capacity of the only subtree, so that their evictions and spills race.
fn hands_every_joblet_back_under_concurrent_adds_and_removals<S: SingleSettings>() {
    const NUM_THREADS: u32 = 4;

    let num_joblets_per_thread = SingleTree::<S>::NUM_JOBLETS_PER_SUBTREE * 8;
    let num_joblets = NUM_THREADS * num_joblets_per_thread;

    let joblets = Joblets::new(num_joblets);
    let tree = SingleTree::<S>::new(1).unwrap();

    let num_ready = AtomicU32::new(0);
    let num_removed = AtomicU32::new(0);
    let is_aborted = AtomicBool::new(false);

    let work = |thread_index, context: &mut SingleContext<'_, S>| {
        let _abort_on_panic = AbortOnPanic(&is_aborted);
        let mut removed = Vec::new();

        let mut try_take = |context: &mut SingleContext<'_, S>| {
            let joblet = tree.try_remove(context);

            if let Some(joblet) = joblet {
                num_removed.fetch_add(1, Ordering::Relaxed);
                removed.push(joblets.index_of(joblet));
            }

            joblet.is_some()
        };

        num_ready.fetch_add(1, Ordering::SeqCst);
        while num_ready.load(Ordering::SeqCst) != NUM_THREADS {
            std::thread::yield_now();
        }

        for index in 0..num_joblets_per_thread {
            let joblet = joblets.get(thread_index * num_joblets_per_thread + index);
            add(&tree, context, joblet, index % NUM_PRIORITIES as u32);

            if index.is_multiple_of(3) {
                try_take(context);
            }
        }

        while num_removed.load(Ordering::Relaxed) != num_joblets
            && !is_aborted.load(Ordering::Relaxed)
        {
            if !try_take(context) {
                std::thread::yield_now();
            }
        }

        removed
    };

    let mut contexts = [(); NUM_THREADS as usize].map(|()| SingleContext::new(&tree));

    let mut removed = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..)
            .zip(&mut contexts)
            .map(|(thread_index, context)| {
                let work = &work;
                scope.spawn(move || work(thread_index, context))
            })
            .collect();

        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>()
    });

    removed.sort_unstable();
    assert!(
        removed.into_iter().eq(0..num_joblets),
        "every joblet comes back once"
    );

    assert_recovered(&tree, &mut contexts);
}
