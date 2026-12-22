// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Model checks of the lock-free protocols, ported from `tests/genmc` of the C++ library, with loom for `GenMC`.
//!
//! Every test runs two threads on a tiny tree through their interleavings, all of them or, for the largest models, those
//! with a bounded number of preemptions, and then checks that no joblet was lost
//! or returned twice, and that every free entry is still reachable. Each runs with the four layouts of a tree:
//!
//! - `single_subtree`: no level above the subtree, which the two contexts share.
//! - `single_domain`: one root mask above two subtrees.
//! - `domain_per_subtree`: every clear and every publish crosses the top level.
//! - `one_domain`: the top bit stays set while the masks of the domain change under it.
//!
//! Run them with `cargo make test-loom`, or:
//!
//! ```text
//! RUSTFLAGS="--cfg loom" cargo test --release --test loom
//! ```
//!
//! Loom explores the C11 orderings, except that it treats a `SeqCst` access as `AcqRel`: it may report an execution that
//! C11 forbids, and never the reverse. The tree relies on `SeqCst` fences, which loom does model.

#![cfg(loom)]
#![expect(
    unsafe_code,
    reason = "adds are unsafe: the joblets live as long as the tree"
)]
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

use core::marker::PhantomData;
use core::ops::Deref;
use core::ptr::NonNull;

use joblet::{
    IdleWake, IdleWakeMode, Joblet, MultiDomain, NoIdleWake, SingleDomain, SingleSubtree,
    ThreadContext, Topology, Tree, TreeSettings,
};
use loom::sync::atomic::Ordering::{Relaxed, SeqCst};
use loom::sync::atomic::{AtomicU32, fence};
use loom::thread;

type Handle = NonNull<Joblet>;

/// Two entries per leaf, few leaves, and the options that change the protocols.
struct Tiny<
    L,
    I,
    const DEFER_CLEAR: bool,
    const RELEASE_CACHE: bool,
    const RELAXED_WALK: bool,
    const NUM_LEAVES: u32,
>(PhantomData<(L, I)>);

impl<
    L: Layout,
    I: IdleWakeMode,
    const DEFER_CLEAR: bool,
    const RELEASE_CACHE: bool,
    const RELAXED_WALK: bool,
    const NUM_LEAVES: u32,
> TreeSettings for Tiny<L, I, DEFER_CLEAR, RELEASE_CACHE, RELAXED_WALK, NUM_LEAVES>
{
    type Topology = L::Topology;
    type Handle = Handle;
    type IdleWake = I;

    const DEFER_CACHED_LEAF_CLEAR: bool = DEFER_CLEAR;
    const FREE_ENTRY_RELEASE_CACHE: bool = RELEASE_CACHE;
    const RELAXED_PRIORITY_WALK: bool = RELAXED_WALK;
    const NUM_LEAF_NODES_PER_SUBTREE: u32 = NUM_LEAVES;
    const NUM_JOBLETS_PER_LEAF_NODE: u32 = 2;
}

/// The levels above the subtrees.
trait Layout: 'static {
    type Topology: Topology;

    fn new_tree<const N: usize, S: TreeSettings<Topology = Self::Topology>>(
        num_subtrees: u32,
    ) -> Option<Tree<N, S>>;
}

/// No level above the subtree. Such a tree has one subtree, whatever number it is asked for, so both contexts of a test
/// share it.
struct OneSubtree;
/// One root mask above the subtrees.
struct OneRoot;
/// A domain for each subtree, so that every publish and every clear crosses the top level.
struct DomainPerSubtree;
/// All subtrees in one domain, so that they share its bit at the top.
struct OneDomain;

impl Layout for OneSubtree {
    type Topology = SingleSubtree;

    fn new_tree<const N: usize, S: TreeSettings<Topology = SingleSubtree>>(
        num_subtrees: u32,
    ) -> Option<Tree<N, S>> {
        Tree::new(num_subtrees)
    }
}

impl Layout for OneRoot {
    type Topology = SingleDomain;

    fn new_tree<const N: usize, S: TreeSettings<Topology = SingleDomain>>(
        num_subtrees: u32,
    ) -> Option<Tree<N, S>> {
        Tree::new(num_subtrees)
    }
}

impl Layout for DomainPerSubtree {
    type Topology = MultiDomain;

    fn new_tree<const N: usize, S: TreeSettings<Topology = MultiDomain>>(
        num_subtrees: u32,
    ) -> Option<Tree<N, S>> {
        Tree::with_domains(&[1, 1][..num_subtrees as usize])
    }
}

impl Layout for OneDomain {
    type Topology = MultiDomain;

    fn new_tree<const N: usize, S: TreeSettings<Topology = MultiDomain>>(
        num_subtrees: u32,
    ) -> Option<Tree<N, S>> {
        Tree::with_domains(&[num_subtrees])
    }
}

/// A tree and its joblets with the `'static` lifetime that the threads of loom need.
struct World<const N: usize, S: TreeSettings<Handle = Handle>> {
    tree: &'static Tree<N, S>,
    joblets: &'static [Joblet],
}

impl<const N: usize, S: TreeSettings<Handle = Handle>> Clone for World<N, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<const N: usize, S: TreeSettings<Handle = Handle>> Copy for World<N, S> {}

impl<const N: usize, S: TreeSettings<Handle = Handle>> Deref for World<N, S> {
    type Target = Tree<N, S>;

    fn deref(&self) -> &Tree<N, S> {
        self.tree
    }
}

type Context<const N: usize, S> = ThreadContext<'static, N, S>;

impl<const N: usize, S: TreeSettings<Handle = Handle>> World<N, S> {
    fn new<L: Layout<Topology = S::Topology>>(num_subtrees: u32, num_joblets: usize) -> Self {
        let tree = L::new_tree::<N, S>(num_subtrees).unwrap();
        let joblets: Box<[Joblet]> = (0..num_joblets).map(|_| Joblet::new()).collect();

        Self {
            tree: Box::leak(Box::new(tree)),
            joblets: Box::leak(joblets),
        }
    }

    fn context(self, subtree_index: u32) -> Context<N, S> {
        ThreadContext::with_subtree(self.tree, subtree_index)
    }

    /// Adds one of the joblets, which the test adds once.
    fn add_joblet(
        self,
        context: &mut Context<N, S>,
        index: usize,
        priority: u32,
    ) -> <S::IdleWake as IdleWakeMode>::AddResult {
        // SAFETY: the joblet lives as long as the tree, and is in no tree.
        unsafe {
            self.tree
                .add(context, NonNull::from(&self.joblets[index]), priority)
        }
    }

    fn index_of(self, joblet: Handle) -> usize {
        self.joblets
            .iter()
            .position(|candidate| NonNull::from(candidate) == joblet)
            .unwrap()
    }

    /// Removes what is left through one context, checks that the joblets of `expected_mask` came back once, and fills
    /// the tree to find every free entry. Frees the tree.
    fn finish(
        self,
        mut drain_context: Context<N, S>,
        mut other_context: Context<N, S>,
        expected_mask: u32,
        removed: &[Option<Handle>],
    ) {
        let capacity = self.tree.capacity();
        let mut removed_mask = 0;
        let mut record = |joblet| {
            let bit = 1 << self.index_of(joblet);
            assert_eq!(removed_mask & bit, 0, "a joblet came back twice");
            removed_mask |= bit;
        };

        // What the threads removed, and then what is left. Nobody else runs any more, so the drain finds every joblet
        // that can be reached.
        removed.iter().copied().flatten().for_each(&mut record);
        while let Some(joblet) = self.tree.try_remove(&mut drain_context) {
            record(joblet);
        }
        assert_eq!(removed_mask, expected_mask, "a joblet is stranded");

        drain_context.flush();
        other_context.flush();
        self.assert_empty();

        // Refill to the capacity, to check that every free entry can be reached through the free masks. A stranded free
        // bit makes an add spill early.
        let refill: Box<[Joblet]> = (0..capacity).map(|_| Joblet::new()).collect();
        for joblet in &refill {
            // SAFETY: the joblets are in no tree, and leave this one below.
            drop(unsafe { self.tree.add(&mut drain_context, joblet.into(), 0) });
        }
        drain_context.flush();

        let stats = self.tree.stats();
        assert_eq!(stats.num_total_joblets, capacity, "the tree is full");
        assert_eq!(stats.num_spilled_joblets, 0, "a free entry is stranded");
        assert_eq!(stats.num_free_entries, 0, "the tree is full");

        for _ in 0..capacity {
            assert!(self.tree.try_remove(&mut drain_context).is_some());
        }
        drain_context.flush();
        self.assert_empty();

        drop(drain_context);
        drop(other_context);
        // SAFETY: `new` leaked these boxes, and the contexts and the threads that used them are gone.
        unsafe {
            drop(Box::from_raw(core::ptr::from_ref(self.tree).cast_mut()));
            drop(Box::from_raw(core::ptr::from_ref(self.joblets).cast_mut()));
        }
    }

    fn assert_empty(self) {
        let stats = self.tree.stats();
        assert_eq!(stats.num_total_joblets, 0, "the tree is empty");
        assert_eq!(stats.num_spilled_joblets, 0, "nothing is spilled");
        assert_eq!(
            stats.num_free_entries,
            self.tree.capacity(),
            "every entry is free"
        );
    }
}

/// The preemptions per execution in the large models. Without a bound, some do not finish within ten minutes.
///
/// `LOOM_MAX_PREEMPTIONS` overrides it, for all the models.
const MAX_PREEMPTIONS: usize = 4;

/// Explores the executions of a test: all of them, or those with up to [`MAX_PREEMPTIONS`].
fn explore(is_bounded: bool, test: impl Fn() + Sync + Send + 'static) {
    let mut builder = loom::model::Builder::new();
    if is_bounded && builder.preemption_bound.is_none() {
        builder.preemption_bound = Some(MAX_PREEMPTIONS);
    }
    builder.check(test);
}

fn is_large(test: &str) -> bool {
    matches!(test, "check_deferred_leaf_clear" | "check_spill_counts")
}

/// Runs a test once per layout, as `name::<layout>`.
macro_rules! layout_tests {
    ($($(#[$meta:meta])* $name:ident($($test:tt)+))*) => {
        $(
            mod $name {
                use super::*;

                layout_tests!(@layout [$(#[$meta])*] single_subtree OneSubtree, $($test)+);
                layout_tests!(@layout [$(#[$meta])*] single_domain OneRoot, $($test)+);
                layout_tests!(@layout [$(#[$meta])*] domain_per_subtree DomainPerSubtree, $($test)+);
                layout_tests!(@layout [$(#[$meta])*] one_domain OneDomain, $($test)+);
            }
        )*
    };
    (@layout [$($meta:tt)*] $layout:ident $type:ident, $test:ident $(, $argument:literal)*) => {
        $($meta)*
        #[test]
        fn $layout() {
            explore(is_large(stringify!($test)), $test::<$type $(, $argument)*>);
        }
    };
}

layout_tests! {
    work_mask_strand(check_work_mask_strand, false)
    work_mask_strand_deferred(check_work_mask_strand, true)
    deferred_leaf_clear(check_deferred_leaf_clear)
    free_mask_strand(check_free_mask_strand)
    spill_counts(check_spill_counts)
    park_event_count(check_park_event_count, false)
    park_event_count_relaxed_walk(check_park_event_count, true)
    park_after_stale_bit(check_park_after_stale_bit, false)
    park_after_stale_bit_relaxed_walk(check_park_after_stale_bit, true)
    park_masked_event_count(check_park_masked_event_count)
    idle_wake(check_idle_wake, false)
    idle_wake_relaxed_walk(check_idle_wake, true)
}

/// The bits of the parents of a work mask are written unconditionally.
///
/// One thread adds to the leaf that the other one empties: that one removes the joblet that was there, and clears the
/// bits of the leaf in the masks above. The repair of the parent bits must not strand the new joblet.
fn check_work_mask_strand<L: Layout, const DEFER_CLEAR: bool>() {
    let world = World::<2, Tiny<L, NoIdleWake, DEFER_CLEAR, true, false, 2>>::new::<L>(2, 2);
    let mut context_0 = world.context(0);
    let mut context_1 = world.context(1);
    // The context caches the other entry of the leaf, so the next add goes there.
    world.add_joblet(&mut context_0, 0, 0);

    let producer = thread::spawn(move || {
        world.add_joblet(&mut context_0, 1, 0);
        context_0
    });
    let thief = thread::spawn(move || (world.try_remove(&mut context_1), context_1));

    let context_0 = producer.join().unwrap();
    let (removed, context_1) = thief.join().unwrap();
    // Drain from the other subtree: a joblet that is left has to show in the root mask.
    world.finish(context_1, context_0, 0b11, &[removed]);
}

/// A removal leaves the work bit of its cached leaf set, and the same thread adds again while a thief sees the stale
/// bit and clears it. No joblet of either priority may be stranded, and no free entry may leak.
///
/// With two subtrees, the clear is deferred because the context still adds to that leaf, and because its subtree holds
/// no work of a lower priority. With one, it holds the other joblet.
fn check_deferred_leaf_clear<L: Layout>() {
    let world = World::<2, Tiny<L, NoIdleWake, true, true, false, 2>>::new::<L>(2, 3);
    let mut context_0 = world.context(0);
    let mut context_1 = world.context(1);
    // Priority 0 goes to subtree 0, into the leaf that the context caches. Priority 1 goes to subtree 1, if there is
    // one.
    world.add_joblet(&mut context_0, 0, 0);
    world.add_joblet(&mut context_1, 1, 1);

    let owner = thread::spawn(move || {
        let removed = world.try_remove(&mut context_0);
        world.add_joblet(&mut context_0, 2, 0);
        (removed, context_0)
    });
    let thief = thread::spawn(move || (world.try_remove(&mut context_1), context_1));

    let (removed_0, context_0) = owner.join().unwrap();
    let (removed_1, context_1) = thief.join().unwrap();
    world.finish(context_1, context_0, 0b111, &[removed_0, removed_1]);
}

/// The free masks follow the same rule. An add finds a leaf full and clears its free bit while a removal gives an entry
/// of that leaf back.
///
/// The refill after that shows that the free bit of the leaf did not stay clear.
fn check_free_mask_strand<L: Layout>() {
    let world = World::<2, Tiny<L, NoIdleWake, false, false, false, 2>>::new::<L>(2, 3);
    let mut context_0 = world.context(0);
    let mut context_1 = world.context(1);
    // Fill both entries of the first leaf, which also empties the add cache of the context. The free bit of the leaf
    // stays set until a scan finds the leaf full.
    world.add_joblet(&mut context_0, 0, 0);
    world.add_joblet(&mut context_0, 1, 0);

    let adder = thread::spawn(move || {
        world.add_joblet(&mut context_0, 2, 0);
        context_0
    });
    let remover = thread::spawn(move || (world.try_remove(&mut context_1), context_1));

    let context_0 = adder.join().unwrap();
    let (removed, context_1) = remover.join().unwrap();
    world.finish(context_0, context_1, 0b111, &[removed]);
}

/// An add spills while a removal finds the spill list empty and clears the stale spill masks. The clear reads the count
/// of spilled joblets again after that, with a `fetch_add(0)`, and must not strand the joblet.
fn check_spill_counts<L: Layout>() {
    let world = World::<2, Tiny<L, NoIdleWake, false, false, false, 1>>::new::<L>(1, 4);
    let mut context_0 = world.context(0);
    let mut context_1 = world.context(0);
    // The subtree has two entries: two resident joblets and a spilled one, which takes the entry of the one removed
    // here. The tree is still full after that, and no joblet is spilled any more, but the spill masks are still set.
    world.add_joblet(&mut context_0, 0, 0);
    world.add_joblet(&mut context_0, 1, 0);
    world.add_joblet(&mut context_0, 2, 0);
    let removed_before = world.try_remove(&mut context_1);
    assert!(removed_before.is_some());

    let spiller = thread::spawn(move || {
        world.add_joblet(&mut context_0, 3, 0);
        context_0
    });
    let drainer = thread::spawn(move || (world.try_remove(&mut context_1), context_1));

    let context_0 = spiller.join().unwrap();
    let (removed, context_1) = drainer.join().unwrap();
    world.finish(context_1, context_0, 0b1111, &[removed_before, removed]);
}

/// The guarantee that a sleeping worker rests on: either its last removal takes the joblet, or the producer sees the
/// waiter and wakes it.
fn park<const N: usize, S: TreeSettings<Handle = Handle>>(
    world: World<N, S>,
    mut context_0: Context<N, S>,
    mut context_1: Context<N, S>,
    joblet_index: usize,
    remove: fn(&Tree<N, S>, &mut Context<N, S>) -> Option<Handle>,
) {
    let num_waiters = loom::sync::Arc::new(AtomicU32::new(0));

    let producer = thread::spawn({
        let num_waiters = loom::sync::Arc::clone(&num_waiters);
        move || {
            drop(world.add_joblet(&mut context_0, joblet_index, 1));
            // As in `notify_after_add` of `park.rs`: the fence is between the add and the load of the waiters.
            fence(SeqCst);
            (num_waiters.load(Relaxed) != 0, context_0)
        }
    });
    let worker = thread::spawn(move || {
        // As in `prepare_wait` of `park.rs`: announce first, then look at the tree for the last time.
        num_waiters.fetch_add(1, SeqCst);
        fence(SeqCst);
        (remove(world.tree, &mut context_1), context_1)
    });

    let (is_woken, context_0) = producer.join().unwrap();
    let (removed, context_1) = worker.join().unwrap();
    assert!(
        removed.is_some() || is_woken,
        "the worker sleeps next to a joblet"
    );
    world.finish(context_1, context_0, 1 << joblet_index, &[removed]);
}

/// The joblet has priority 1. With two subtrees, it is not in the one of the worker.
fn check_park_event_count<L: Layout, const RELAXED_WALK: bool>() {
    let world = World::<2, Tiny<L, NoIdleWake, true, true, RELAXED_WALK, 2>>::new::<L>(2, 1);

    park(
        world,
        world.context(0),
        world.context(1),
        0,
        |tree, context| tree.try_remove(context),
    );
}

/// The worker has to go past the bit of priority 0 that a deferred clear left set. With one subtree, that removal
/// misses in the drain, and must go on to priority 1.
fn check_park_after_stale_bit<L: Layout, const RELAXED_WALK: bool>() {
    let world = World::<2, Tiny<L, NoIdleWake, true, true, RELAXED_WALK, 2>>::new::<L>(2, 2);
    let mut context_1 = world.context(1);
    // From the leaf that the context adds to, so that the clear of the bit is deferred.
    world.add_joblet(&mut context_1, 0, 0);
    assert!(world.try_remove(&mut context_1).is_some());

    park(world, world.context(0), context_1, 1, |tree, context| {
        tree.try_remove(context)
    });
}

/// As above with a mask of priorities, for which a worker tries once more than the mask has priorities, because each
/// stale bit can make it miss.
fn check_park_masked_event_count<L: Layout>() {
    let world = World::<2, Tiny<L, NoIdleWake, true, true, false, 2>>::new::<L>(2, 2);
    let mut context_1 = world.context(1);
    world.add_joblet(&mut context_1, 0, 0);
    assert!(
        world
            .try_remove_masked(&mut context_1, 0b11, u64::MAX)
            .is_some()
    );

    park(world, world.context(0), context_1, 1, |tree, context| {
        // Two priorities, so three attempts.
        (0..3).find_map(|_| tree.try_remove_masked(context, 0b11, u64::MAX))
    });
}

/// The same guarantee with the idle mask of the tree instead of a count of waiters: either the last removal takes the
/// joblet, or the producer claims the subtree of the worker to wake it.
fn check_idle_wake<L: Layout, const RELAXED_WALK: bool>() {
    let world = World::<2, Tiny<L, IdleWake, true, true, RELAXED_WALK, 2>>::new::<L>(2, 1);
    let mut context_0 = world.context(0);
    let mut context_1 = world.context(1);

    let producer = thread::spawn(move || {
        let idle_mask = world.add_joblet(&mut context_0, 0, 1);
        let is_claimed = !idle_mask.is_empty()
            && world
                .claim_idle_worker(idle_mask, u64::MAX, u64::MAX)
                .is_some();
        (is_claimed, context_0)
    });
    let worker = thread::spawn(move || {
        world.announce_idle(&context_1);
        let removed = world.try_remove(&mut context_1);
        if removed.is_some() {
            world.cancel_idle(&context_1);
        }
        (removed, context_1)
    });

    let (is_claimed, context_0) = producer.join().unwrap();
    let (removed, context_1) = worker.join().unwrap();
    assert!(
        removed.is_some() || is_claimed,
        "the worker sleeps next to a joblet"
    );
    world.finish(context_1, context_0, 0b1, &[removed]);
}

/// Announces an idle worker, tries one last removal, and tells whether the worker stays awake.
fn try_park<L: Layout, const CHECK_CONTAINS: bool>(
    world: World<1, Tiny<L, IdleWake, true, true, false, 1>>,
    context: &mut Context<1, Tiny<L, IdleWake, true, true, false, 1>>,
) -> (Option<Handle>, bool) {
    world.announce_idle(context);
    let removed = world.try_remove(context);
    let is_awake = removed.is_some() || (CHECK_CONTAINS && world.contains(1));
    if is_awake {
        world.cancel_idle(context);
    }
    (removed, is_awake)
}

/// The last removal of a worker clears a stale bit for a moment, in which a second worker wakes for a joblet, misses it
/// and goes back to sleep. The first one then has to look at the tree once more: `contains`.
///
/// The tree has one priority, and two subtrees of one leaf. One thread is worker T of subtree 0: it announces that it
/// is idle, tries a last removal, and looks at `contains` before it sleeps. The other thread is the producer, which
/// adds a joblet to subtree 0 and prefers to claim subtree 1. If it does, the thread goes on as worker W of subtree 1,
/// which wakes up, looks for the joblet, and parks again when it misses.
///
/// Without `contains`, W can do all of this while T has the bit cleared. T then restores the bit, and sleeps with the
/// joblet stranded. `contains` runs after that clear is over, so T sees the joblet.
fn check_idle_wake_two_workers<L: Layout, const CHECK_CONTAINS: bool>() {
    let world = World::<1, Tiny<L, IdleWake, true, true, false, 1>>::new::<L>(2, 3);
    let mut context_t = world.context(0);
    let mut context_w = world.context(1);
    let mut producer_context = world.context(0);

    // The worker leaves the stale bit of a leaf that it adds to, while the producer holds the other entry of that leaf
    // for its next joblet. With one seed joblet, as in C++, the worker holds both entries: the joblet goes to the other
    // subtree, and no execution reaches the window.
    let _idle_mask = world.add_joblet(&mut context_t, 0, 0);
    let _idle_mask = world.add_joblet(&mut context_t, 2, 0);
    assert!(world.try_remove(&mut producer_context).is_some());
    assert!(world.try_remove(&mut context_t).is_some());
    assert!(world.contains(1), "the bit of the leaf is stale");
    // Worker W sleeps already.
    world.announce_idle(&context_w);

    let worker_t = thread::spawn(move || {
        let result = try_park::<L, CHECK_CONTAINS>(world, &mut context_t);
        (result, context_t)
    });
    let producer_and_w = thread::spawn(move || {
        let idle_mask = world.add_joblet(&mut producer_context, 1, 0);
        producer_context.flush();
        let result = match world.claim_idle_worker(idle_mask, 1 << 1, u64::MAX) {
            Some(0) => (None, true),
            // Worker W wakes up, looks for work, and tries to park again.
            Some(_) => match world.try_remove(&mut context_w) {
                None => try_park::<L, CHECK_CONTAINS>(world, &mut context_w),
                removed => (removed, true),
            },
            None => (None, false),
        };
        (result, context_w)
    });

    let ((removed_t, is_t_awake), context_t) = worker_t.join().unwrap();
    let ((removed_w, is_w_awake), context_w) = producer_and_w.join().unwrap();
    // Both workers must not sleep while the joblet is still in the tree.
    assert!(
        is_t_awake || is_w_awake,
        "both workers sleep next to a joblet"
    );
    world.finish(context_t, context_w, 0b10, &[removed_t, removed_w]);
}

#[test]
fn idle_wake_two_workers() {
    explore(true, check_idle_wake_two_workers::<OneRoot, true>);
}

/// Shows that the models reach the window that `contains` is there for.
#[test]
#[should_panic(expected = "both workers sleep next to a joblet")]
fn idle_wake_two_workers_needs_contains() {
    explore(true, check_idle_wake_two_workers::<OneRoot, false>);
}
