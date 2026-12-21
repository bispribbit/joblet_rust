//! Port of `tests/sources/test_joblet_tree_allocation.cpp`.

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

use core::hint::spin_loop;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread;

use common::{
    Joblets, NUM_PRIORITIES, TestContext, TestSettings, TestTree, add, flushed_stats,
    num_accounted_entries, variant_tests,
};
use joblet::Priority;

variant_tests! {
    exhaustion_single_threaded,
    integrity_multi_threaded,
    borrows_free_entries_from_another_subtree,
    fills_every_subtree,
    strands_no_free_entries_under_oversubscription,
    strands_no_free_subtrees_under_oversubscription,
}

/// Adds `num_joblets` joblets from `first_index` on, all at the same priority.
fn add_range<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
    first_index: u32,
    num_joblets: u32,
) {
    for index in first_index..first_index + num_joblets {
        add(tree, context, joblets.get(index), Priority::Normal.into());
    }
}

/// Drains the tree and checks that every joblet comes back once. A count alone would not show an entry that two joblets
/// were stored into.
fn drain_each_once<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
) {
    let mut was_removed = vec![false; joblets.len() as usize];
    let mut num_removed = 0;

    while let Some(joblet) = tree.try_remove(context) {
        let index = joblets.index_of(joblet);
        let was_removed_before = core::mem::replace(&mut was_removed[index as usize], true);

        assert!(!was_removed_before, "joblet {index} came back twice");
        num_removed += 1;
    }

    assert_eq!(num_removed, joblets.len());
}

/// Empties a tree that no other thread uses, with a new context per subtree.
fn drain_from_every_subtree<S: TestSettings>(tree: &TestTree<S>) {
    for subtree_index in 0..tree.num_subtrees() {
        let mut context = TestContext::with_subtree(tree, subtree_index);
        while tree.try_remove(&mut context).is_some() {}
    }

    assert_eq!(tree.stats().num_total_joblets, 0);
}

/// Checks that the tree holds its capacity and nothing on the spill lists. The free masks of the leaves count the
/// entries of a leaf that is hidden from the adds, so only this shows that every entry can be reached.
fn assert_full<S: TestSettings>(tree: &TestTree<S>) {
    let stats = tree.stats();

    assert_eq!(stats.num_total_joblets, tree.capacity());
    assert_eq!(
        stats.num_joblets[Priority::Normal as usize],
        tree.capacity()
    );
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, 0);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());
}

/// Flushes the context, the only one left, and checks that every entry is free.
fn assert_empty<S: TestSettings>(tree: &TestTree<S>, context: &mut TestContext<'_, S>) {
    let stats = flushed_stats(tree, &mut [context]);

    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
    assert_eq!(num_accounted_entries(&stats), tree.capacity());
}

fn exhaustion_single_threaded<S: TestSettings>() {
    let capacity = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(capacity + 1);
    let refill = Joblets::new(capacity);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    add_range(&tree, &mut context, &joblets, 0, capacity);
    assert_eq!(tree.stats().num_subtrees, 1);
    assert_full(&tree);

    add_range(&tree, &mut context, &joblets, capacity, 1);

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, capacity + 1);
    assert_eq!(stats.num_joblets[Priority::Normal as usize], capacity + 1);
    assert_eq!(stats.num_spilled_joblets, 1);

    drain_each_once(&tree, &mut context, &joblets);
    assert_empty(&tree, &mut context);

    // Every entry can be reached again.
    add_range(&tree, &mut context, &refill, 0, capacity);
    assert_full(&tree);

    drain_each_once(&tree, &mut context, &refill);
    assert_empty(&tree, &mut context);
}

fn integrity_multi_threaded<S: TestSettings>() {
    const NUM_ITERATIONS: u32 = 20;
    const NUM_THREADS: u32 = 4;

    // One subtree of joblets in total, so that nothing spills even if every removal misses.
    let capacity = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_adds_per_thread = capacity / NUM_THREADS;

    for _ in 0..NUM_ITERATIONS {
        let joblets = Joblets::new(capacity);
        let refill = Joblets::new(capacity);
        let tree = TestTree::<S>::new(1).unwrap();
        let mut main_context = TestContext::new(&tree);
        let num_removed = AtomicU32::new(0);

        let churn = |context: &mut TestContext<'_, S>, thread_index: u32| {
            let first_index = thread_index * num_adds_per_thread;

            for index in first_index..first_index + num_adds_per_thread {
                add(&tree, context, joblets.get(index), Priority::Normal.into());

                if tree.try_remove(context).is_some() {
                    num_removed.fetch_add(1, Ordering::Relaxed);
                }
            }
        };

        thread::scope(|scope| {
            for thread_index in 1..NUM_THREADS {
                let churn = &churn;
                let tree = &tree;
                scope.spawn(move || churn(&mut TestContext::new(tree), thread_index));
            }

            churn(&mut main_context, 0);
        });

        while tree.try_remove(&mut main_context).is_some() {
            num_removed.fetch_add(1, Ordering::Relaxed);
        }

        assert_eq!(num_removed.into_inner(), capacity);
        assert_empty(&tree, &mut main_context);

        add_range(&tree, &mut main_context, &refill, 0, capacity);
        assert_full(&tree);

        drain_each_once(&tree, &mut main_context, &refill);
    }
}

fn borrows_free_entries_from_another_subtree<S: TestSettings>() {
    const NUM_SUBTREES: u32 = 2;

    let joblets = Joblets::new(NUM_SUBTREES * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
    let mut main_context = TestContext::new(&tree);

    // The second round only fits if every borrowed entry went back to the subtree that lent it.
    for _ in 0..2 {
        // One context adds everything, so half of the joblets need an entry of the other subtree.
        thread::scope(|scope| {
            scope.spawn(|| {
                let mut context = TestContext::new(&tree);
                add_range(&tree, &mut context, &joblets, 0, joblets.len());
            });
        });

        assert_eq!(tree.stats().num_subtrees, NUM_SUBTREES);
        assert_full(&tree);

        drain_each_once(&tree, &mut main_context, &joblets);
        assert_empty(&tree, &mut main_context);
    }
}

fn fills_every_subtree<S: TestSettings>() {
    let num_subtrees = TestTree::<S>::MAX_SUBTREES;
    let num_joblets_per_subtree = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_subtrees * num_joblets_per_subtree);
    let tree = TestTree::<S>::new(num_subtrees).unwrap();
    let mut main_context = TestContext::new(&tree);

    // The second round only fits if the thief returned every entry to the subtree that it came from.
    for _ in 0..2 {
        // One thread after the other, so that the round robin gives each its own subtree.
        for subtree_index in 0..num_subtrees {
            thread::scope(|scope| {
                scope.spawn(|| {
                    let mut context = TestContext::new(&tree);
                    let first_index = subtree_index * num_joblets_per_subtree;

                    add_range(
                        &tree,
                        &mut context,
                        &joblets,
                        first_index,
                        num_joblets_per_subtree,
                    );
                });
            });
        }

        assert_eq!(tree.stats().num_subtrees, num_subtrees);
        assert_full(&tree);

        drain_each_once(&tree, &mut main_context, &joblets);
        assert_empty(&tree, &mut main_context);
    }
}

/// A regression test for the free leaves of a subtree: a bit that is clear over a leaf with free entries hides them.
/// Threads churn over the boundary where leaves are full, so that releases race with the scans that clear these bits.
fn strands_no_free_entries_under_oversubscription<S: TestSettings>() {
    const NUM_SUBTREES: u32 = 2;
    const NUM_CHURNS_PER_THREAD: u32 = 8192;
    const NUM_ITERATIONS: u32 = 24;

    let num_joblets_per_subtree = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_threads = thread::available_parallelism().map_or(8, |count| count.get() as u32 * 2);

    for iteration in 0..NUM_ITERATIONS {
        let churned = Joblets::new(num_threads * NUM_CHURNS_PER_THREAD);
        let refill = Joblets::new(NUM_SUBTREES * num_joblets_per_subtree);
        let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();

        thread::scope(|scope| {
            for thread_index in 0..num_threads {
                let (tree, churned) = (&tree, &churned);

                scope.spawn(move || {
                    let mut context = TestContext::new(tree);

                    for index in 0..NUM_CHURNS_PER_THREAD {
                        let joblet = churned.get(thread_index * NUM_CHURNS_PER_THREAD + index);
                        add(tree, &mut context, joblet, index % NUM_PRIORITIES as u32);
                        tree.try_remove(&mut context);
                    }
                });
            }
        });

        drain_from_every_subtree(&tree);

        thread::scope(|scope| {
            for subtree_index in 0..NUM_SUBTREES {
                let (tree, refill) = (&tree, &refill);

                scope.spawn(move || {
                    add_range(
                        tree,
                        &mut TestContext::new(tree),
                        refill,
                        subtree_index * num_joblets_per_subtree,
                        num_joblets_per_subtree,
                    );
                });
            }
        });

        let stats = tree.stats();
        assert_eq!(stats.num_spilled_joblets, 0, "iteration {iteration}");
        assert_eq!(
            stats.num_total_joblets,
            tree.capacity(),
            "iteration {iteration}"
        );

        drain_from_every_subtree(&tree);
    }
}

/// A regression test for the free subtrees of the root, which only borrows read.
///
/// Half of the threads drain a full lender subtree and flush after every removal. The other half add to a subtree that
/// stays full, so they borrow these entries back. They may be ahead by one subtree of joblets at most: enough to find
/// the lender full and clear its bit, and little enough for the two other subtrees to hold what the lender cannot, so
/// that nothing spills.
fn strands_no_free_subtrees_under_oversubscription<S: TestSettings>() {
    const NUM_SUBTREES: u32 = 4;
    const LENDER_SUBTREE: u32 = 0;
    const BORROWER_SUBTREE: u32 = 3;
    // The C++ test runs 64 iterations. A debug build needs half a second for each.
    const NUM_ITERATIONS: u32 = if cfg!(debug_assertions) { 16 } else { 64 };

    let num_joblets_per_subtree = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_removals = num_joblets_per_subtree * 2;
    let max_borrow_lead = num_joblets_per_subtree;
    let num_threads_per_side =
        thread::available_parallelism().map_or(4, |count| count.get() as u32);

    let prefill = Joblets::new(2 * num_joblets_per_subtree);
    let borrowed = Joblets::new(num_removals);
    let refill = Joblets::new(NUM_SUBTREES * num_joblets_per_subtree);

    for iteration in 0..NUM_ITERATIONS {
        let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();

        for (first_index, subtree_index) in [
            (0, LENDER_SUBTREE),
            (num_joblets_per_subtree, BORROWER_SUBTREE),
        ] {
            add_range(
                &tree,
                &mut TestContext::with_subtree(&tree, subtree_index),
                &prefill,
                first_index,
                num_joblets_per_subtree,
            );
        }

        let is_started = AtomicBool::new(false);
        let wait_for_start = || {
            while !is_started.load(Ordering::Acquire) {
                thread::yield_now();
            }
        };

        let next_removal = AtomicU32::new(0);
        let num_removals_done = AtomicU32::new(0);
        let next_borrow = AtomicU32::new(0);

        // Hands out the numbers below `num_removals`, once each.
        let take_ticket = |counter: &AtomicU32| {
            let ticket = counter.fetch_add(1, Ordering::Relaxed);
            (ticket < num_removals).then_some(ticket)
        };

        let drain_lender = || {
            let mut context = TestContext::with_subtree(&tree, LENDER_SUBTREE);
            wait_for_start();

            while take_ticket(&next_removal).is_some() {
                while tree.try_remove(&mut context).is_none() {
                    spin_loop();
                }

                // Right away, so that the first free entry of the full lender writes the root mask.
                context.flush();
                num_removals_done.fetch_add(1, Ordering::Release);
            }
        };

        let borrow = || {
            let mut context = TestContext::with_subtree(&tree, BORROWER_SUBTREE);
            wait_for_start();

            while let Some(index) = take_ticket(&next_borrow) {
                while num_removals_done.load(Ordering::Acquire) + max_borrow_lead <= index {
                    thread::yield_now();
                }

                let joblet = borrowed.get(index);
                add(&tree, &mut context, joblet, Priority::Normal.into());
            }
        };

        thread::scope(|scope| {
            for _ in 0..num_threads_per_side {
                scope.spawn(drain_lender);
                scope.spawn(borrow);
            }

            is_started.store(true, Ordering::Release);
        });

        assert_eq!(tree.stats().num_spilled_joblets, 0);
        drain_from_every_subtree(&tree);

        // From one subtree, so that the root mask is the only way to the others.
        add_range(
            &tree,
            &mut TestContext::with_subtree(&tree, BORROWER_SUBTREE),
            &refill,
            0,
            refill.len(),
        );

        let stats = tree.stats();
        assert_eq!(stats.num_spilled_joblets, 0, "iteration {iteration}");
        assert_eq!(
            stats.num_total_joblets,
            tree.capacity(),
            "iteration {iteration}"
        );

        drain_from_every_subtree(&tree);
    }
}
