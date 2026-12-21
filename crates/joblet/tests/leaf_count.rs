//! Port of `tests/sources/test_joblet_tree_leaf_count.cpp`.
//!
//! Every test case is ported, for the same leaf counts. Each runs with the default settings and with every other one
//! flipped. The checks that trees and contexts are valid are not ported: they always are.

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
use core::sync::atomic::{AtomicU32, Ordering};

use common::{
    Joblets, NUM_PRIORITIES, TestContext, TestSettings, TestTree, add, add_batch, flushed_stats,
    num_accounted_entries,
};
use joblet::{
    BoostContext, ContextValidation, DefaultSettings, Joblet, NoIdleWake, Priority, SingleDomain,
    TreeSettings,
};

/// Settings with another leaf count. By hand: `tree_settings!` declares no generic types.
struct LeafCount<const NUM_LEAVES: u32, const IS_FLIPPED: bool, const STARVED_PERIOD: u32 = 0>;

impl<const NUM_LEAVES: u32, const IS_FLIPPED: bool, const STARVED_PERIOD: u32> TreeSettings
    for LeafCount<NUM_LEAVES, IS_FLIPPED, STARVED_PERIOD>
{
    type Topology = SingleDomain;
    type Handle = NonNull<Joblet>;
    type IdleWake = NoIdleWake;

    const FREE_ENTRY_RELEASE_CACHE: bool = DefaultSettings::FREE_ENTRY_RELEASE_CACHE != IS_FLIPPED;
    const FREE_ENTRY_CACHE_BY_POINTER: bool =
        DefaultSettings::FREE_ENTRY_CACHE_BY_POINTER != IS_FLIPPED;
    const DEFER_CACHED_LEAF_CLEAR: bool = DefaultSettings::DEFER_CACHED_LEAF_CLEAR != IS_FLIPPED;
    const SPLIT_DRAIN: bool = DefaultSettings::SPLIT_DRAIN != IS_FLIPPED;
    const RELAXED_PRIORITY_WALK: bool = DefaultSettings::RELAXED_PRIORITY_WALK != IS_FLIPPED;
    const CONTEXT_VALIDATION: ContextValidation = if IS_FLIPPED {
        // SAFETY: every test hands a tree its own contexts.
        #[expect(unsafe_code, reason = "the setting is unsafe to turn off")]
        unsafe {
            ContextValidation::unchecked()
        }
    } else {
        ContextValidation::CHECKED
    };
    const STARVED_REMOVAL_PERIOD: u32 = STARVED_PERIOD;
    const NUM_LEAF_NODES_PER_SUBTREE: u32 = NUM_LEAVES;
}

type StarvedLeafCount<const NUM_LEAVES: u32, const IS_FLIPPED: bool> =
    LeafCount<NUM_LEAVES, IS_FLIPPED, 4>;

/// Runs `fn name<S: TestSettings>()` for every leaf count, as `name::<leaves>::defaults` and `name::<leaves>::flipped`.
macro_rules! leaf_count_tests {
    ($($name:ident<$settings:ident>: $($module:ident = $num_leaves:literal),+;)*) => {
        $(
            mod $name {
                $(
                    mod $module {
                        use crate::$settings;

                        #[test]
                        fn defaults() {
                            crate::$name::<$settings<$num_leaves, false>>();
                        }

                        #[test]
                        fn flipped() {
                            crate::$name::<$settings<$num_leaves, true>>();
                        }
                    }
                )+
            }
        )*
    };
}

leaf_count_tests! {
    reports_capacity_and_size<LeafCount>:
        leaves_1 = 1, leaves_2 = 2, leaves_4 = 4, leaves_8 = 8, leaves_16 = 16, leaves_32 = 32;
    removes_in_order_across_subtrees_and_aliases<LeafCount>:
        leaves_1 = 1, leaves_2 = 2, leaves_4 = 4, leaves_8 = 8, leaves_16 = 16, leaves_32 = 32;
    borrows_evicts_and_spills<LeafCount>:
        leaves_1 = 1, leaves_2 = 2, leaves_4 = 4, leaves_8 = 8;
    batch_add_crosses_leaves_and_spills<LeafCount>:
        leaves_1 = 1, leaves_2 = 2, leaves_4 = 4, leaves_8 = 8;
    boosts_resident_and_spilled_joblets<LeafCount>:
        leaves_1 = 1, leaves_2 = 2, leaves_4 = 4, leaves_8 = 8;
    masked_and_starved_removals<StarvedLeafCount>:
        leaves_1 = 1, leaves_2 = 2, leaves_8 = 8;
    tiny_tree_survives_concurrent_overflow_and_steals<LeafCount>:
        leaves_1 = 1, leaves_2 = 2, leaves_8 = 8;
}

const NUM_SUBTREES: u32 = 2;

/// Removes joblets until the first miss and returns their indices, in the order of the removals.
fn drain<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
) -> Vec<u32> {
    core::iter::from_fn(|| tree.try_remove(context))
        .map(|joblet| joblets.index_of(joblet))
        .collect()
}

fn assert_removed_once_each(mut removed: Vec<u32>, joblets: &Joblets) {
    removed.sort_unstable();
    assert!(
        removed.iter().copied().eq(0..joblets.len()),
        "a joblet was lost or removed twice"
    );
}

/// Checks a tree whose contexts are flushed.
fn assert_empty<S: TestSettings>(tree: &TestTree<S>) {
    let stats = tree.stats();

    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(
        stats.num_free_entries,
        NUM_SUBTREES * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE
    );
}

fn reports_capacity_and_size<S: TestSettings>() {
    const {
        assert!(
            TestTree::<S>::NUM_JOBLETS_PER_SUBTREE
                == S::NUM_LEAF_NODES_PER_SUBTREE * S::NUM_JOBLETS_PER_LEAF_NODE,
            "the leaves make up the subtree"
        );
        assert!(
            TestTree::<S>::size_in(64) < TestTree::<DefaultSettings>::size_in(64),
            "fewer leaves take less memory"
        );
    }

    // A buffer of the exact size, at the first aligned address.
    let size = TestTree::<S>::size_in(NUM_SUBTREES);
    let mut memory = vec![MaybeUninit::uninit(); size + TestTree::<S>::BUFFER_ALIGNMENT];
    let offset = memory
        .as_ptr()
        .align_offset(TestTree::<S>::BUFFER_ALIGNMENT);
    let tree = TestTree::<S>::new_in(&mut memory[offset..offset + size], NUM_SUBTREES).unwrap();

    assert_eq!(tree.stats().num_subtrees, NUM_SUBTREES);
    assert_empty(&tree);
}

fn removes_in_order_across_subtrees_and_aliases<S: TestSettings>() {
    // Three contexts per subtree. The third one has more to tell apart than one or two leaves have lanes, which must
    // not spill into its subtree lane.
    const NUM_CONTEXTS: u32 = 6;
    const NUM_PER_CONTEXT_AND_PRIORITY: u32 = 4;
    const NUM_PER_PRIORITY: u32 = NUM_CONTEXTS * NUM_PER_CONTEXT_AND_PRIORITY;

    let joblets = Joblets::new(NUM_PER_PRIORITY * NUM_PRIORITIES as u32);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
    let mut contexts: Vec<_> = (0..NUM_CONTEXTS).map(|_| TestContext::new(&tree)).collect();

    // The least important joblets go in first.
    for priority in (0..NUM_PRIORITIES as u32).rev() {
        for index in 0..NUM_PER_PRIORITY {
            let context = &mut contexts[(index / NUM_PER_CONTEXT_AND_PRIORITY) as usize];
            let joblet = joblets.get(priority * NUM_PER_PRIORITY + index);
            add(&tree, context, joblet, priority);
        }
    }

    for context in &mut contexts {
        context.flush();
    }

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, joblets.len());
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    // The contexts take turns, so that the bias of each one moves on, until all of them miss.
    let mut removed = Vec::new();
    let mut num_misses = 0;

    for context_index in (0..contexts.len()).cycle() {
        if let Some(joblet) = tree.try_remove(&mut contexts[context_index]) {
            removed.push(joblets.index_of(joblet));
            num_misses = 0;
        } else {
            num_misses += 1;

            if num_misses == NUM_CONTEXTS {
                break;
            }
        }
    }

    assert!(removed.is_sorted_by_key(|index| index / NUM_PER_PRIORITY));
    assert_removed_once_each(removed, &joblets);

    drop(contexts);
    assert_empty(&tree);
}

fn borrows_evicts_and_spills<S: TestSettings>() {
    const NUM_HIGH: u32 = 32;
    const NUM_EXTRA_LOW: u32 = 32;

    let capacity = NUM_SUBTREES * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(capacity + NUM_HIGH + NUM_EXTRA_LOW);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    let other_context = TestContext::with_subtree(&tree, 1);

    // Fill subtree 0, and borrow every entry of subtree 1.
    for index in 0..capacity {
        add(
            &tree,
            &mut context,
            joblets.get(index),
            Priority::Low.into(),
        );
    }

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, capacity);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, 0);

    // The high joblets evict low ones. The low joblets after them have nothing to evict, and spill.
    let high = capacity..capacity + NUM_HIGH;

    for index in high.clone() {
        add(
            &tree,
            &mut context,
            joblets.get(index),
            Priority::High.into(),
        );
    }

    for index in high.end..joblets.len() {
        add(
            &tree,
            &mut context,
            joblets.get(index),
            Priority::Low.into(),
        );
    }

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, joblets.len());
    assert_eq!(stats.num_spilled_joblets, NUM_HIGH + NUM_EXTRA_LOW);
    assert_eq!(stats.num_free_entries, 0);
    assert_eq!(num_accounted_entries(&stats), capacity);
    #[cfg(feature = "eviction_stats")]
    assert_eq!(stats.num_evictions, u64::from(NUM_HIGH));

    let removed = drain(&tree, &mut context, &joblets);
    assert!(
        removed[..NUM_HIGH as usize]
            .iter()
            .all(|index| high.contains(index))
    );
    assert_removed_once_each(removed, &joblets);

    drop((context, other_context));
    assert_empty(&tree);
}

fn batch_add_crosses_leaves_and_spills<S: TestSettings>() {
    const NUM_SPILLED: u32 = 40;

    let capacity = NUM_SUBTREES * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(capacity + NUM_SPILLED);
    let batch: Vec<_> = (0..joblets.len()).map(|index| joblets.get(index)).collect();
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);

    add_batch(&tree, &mut context, &batch, Priority::Normal.into());

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, joblets.len());
    assert_eq!(stats.num_spilled_joblets, NUM_SPILLED);
    assert_eq!(num_accounted_entries(&stats), capacity);

    assert_removed_once_each(drain(&tree, &mut context, &joblets), &joblets);

    drop(context);
    assert_empty(&tree);
}

fn boosts_resident_and_spilled_joblets<S: TestSettings>() {
    const BUDGET: u32 = 24;

    let num_low = NUM_SUBTREES * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE + 32;

    let joblets = Joblets::new(num_low + 1);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    let mut boost_context = BoostContext::new(&tree);

    for index in 0..num_low {
        add(
            &tree,
            &mut context,
            joblets.get(index),
            Priority::Low.into(),
        );
    }

    add(
        &tree,
        &mut context,
        joblets.get(num_low),
        Priority::Realtime.into(),
    );

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_ne!(stats.num_spilled_joblets, 0);

    assert_eq!(tree.boost_n(&mut boost_context, BUDGET), BUDGET);
    assert_eq!(tree.stats().num_joblets[Priority::Normal as usize], BUDGET);

    // Enough calls for the cursor to wrap around a small tree and for the spill lists to get their turn.
    let num_boosted: u32 = (1..16)
        .map(|_| tree.boost_n(&mut boost_context, BUDGET))
        .sum();

    assert_ne!(num_boosted, 0);
    assert_ne!(tree.stats().num_joblets[Priority::High as usize], 0);

    assert_removed_once_each(drain(&tree, &mut context, &joblets), &joblets);

    drop(context);
    assert_empty(&tree);
}

fn masked_and_starved_removals<S: TestSettings>() {
    const NUM_PER_PRIORITY: u32 = 40;

    // The high joblets first, then the low ones.
    let joblets = Joblets::new(2 * NUM_PER_PRIORITY);
    let is_low = |index: u32| index >= NUM_PER_PRIORITY;

    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
    let mut contexts = [0, 1].map(|index| TestContext::with_subtree(&tree, index));

    // The high work is all in subtree 1, the low work in both.
    for index in 0..NUM_PER_PRIORITY {
        add(
            &tree,
            &mut contexts[1],
            joblets.get(index),
            Priority::High.into(),
        );

        let context = &mut contexts[(index % 2) as usize];
        let joblet = joblets.get(NUM_PER_PRIORITY + index);
        add(&tree, context, joblet, Priority::Low.into());
    }

    let [context, other_context] = &mut contexts;
    flushed_stats(&tree, &mut [context, other_context]);

    // Low work only, from the home subtree only.
    let masked = tree
        .try_remove_masked(context, 1 << Priority::Low as u32, 0)
        .map(|joblet| joblets.index_of(joblet))
        .unwrap();
    assert!(is_low(masked));

    // One removal in four serves the low joblets, so one of them comes out before the last high joblet.
    let mut removed = drain(&tree, context, &joblets);
    let first_low = removed.iter().position(|&index| is_low(index)).unwrap();
    let last_high = removed.iter().rposition(|&index| !is_low(index)).unwrap();
    assert!(first_low < last_high);

    removed.push(masked);
    assert_removed_once_each(removed, &joblets);

    drop(contexts);
    assert_empty(&tree);
}

/// Counts the removals of every joblet, from any thread.
///
/// Workers record what they see and the test checks it after they are done: a panic in one worker would leave the
/// others waiting for its joblets forever.
struct Tally<'joblets> {
    joblets: &'joblets Joblets,
    num_times_removed: Vec<AtomicU32>,
    num_removed: AtomicU32,
    num_unknown: AtomicU32,
}

impl<'joblets> Tally<'joblets> {
    fn new(joblets: &'joblets Joblets) -> Self {
        Self {
            joblets,
            num_times_removed: (0..joblets.len()).map(|_| AtomicU32::new(0)).collect(),
            num_removed: AtomicU32::new(0),
            num_unknown: AtomicU32::new(0),
        }
    }

    fn record(&self, joblet: NonNull<Joblet>) {
        let first = self.joblets.get(0).addr().get();
        let index = joblet.addr().get().wrapping_sub(first) / size_of::<Joblet>();

        self.num_times_removed
            .get(index)
            .unwrap_or(&self.num_unknown)
            .fetch_add(1, Ordering::Relaxed);
        self.num_removed.fetch_add(1, Ordering::Release);
    }

    fn num_removed(&self) -> u32 {
        self.num_removed.load(Ordering::Acquire)
    }

    /// Checks that every joblet was removed once.
    fn assert_complete(&self) {
        let num_wrong = self
            .num_times_removed
            .iter()
            .filter(|count| count.load(Ordering::Relaxed) != 1)
            .count();

        assert_eq!(
            self.num_unknown.load(Ordering::Relaxed),
            0,
            "unknown joblets"
        );
        assert_eq!(num_wrong, 0, "joblets lost or removed twice");
        assert_eq!(self.num_removed(), self.joblets.len(), "removed joblets");
    }
}

fn tiny_tree_survives_concurrent_overflow_and_steals<S: TestSettings>() {
    const NUM_THREADS: u32 = 4;

    // More than the tree holds, so that the threads spill and steal at the same time.
    let capacity = NUM_SUBTREES * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_per_thread = capacity / NUM_THREADS + 64;

    let joblets = Joblets::new(NUM_THREADS * num_per_thread);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();

    let tally = Tally::new(&joblets);
    let num_ready = AtomicU32::new(0);

    let run_worker = |thread_index| {
        let mut context = TestContext::new(&tree);

        // They start together, to get in each other's way.
        num_ready.fetch_add(1, Ordering::Release);

        while num_ready.load(Ordering::Acquire) != NUM_THREADS {
            std::thread::yield_now();
        }

        for index in 0..num_per_thread {
            let joblet = joblets.get(thread_index * num_per_thread + index);
            add(&tree, &mut context, joblet, index % NUM_PRIORITIES as u32);
        }

        while tally.num_removed() < joblets.len() {
            if let Some(joblet) = tree.try_remove(&mut context) {
                tally.record(joblet);
            }
        }
    };

    std::thread::scope(|scope| {
        for thread_index in 0..NUM_THREADS {
            let run_worker = &run_worker;
            scope.spawn(move || run_worker(thread_index));
        }
    });

    tally.assert_complete();
    assert_empty(&tree);
}
