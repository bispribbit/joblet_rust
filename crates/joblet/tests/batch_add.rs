//! Port of `tests/sources/test_joblet_tree_batch_add.cpp`.
//!
//! "tree batch add traps an unregistered context" uses the context of another tree: a context is always bound here.
//!
//! A batch promises no order within a priority, so these tests look at which joblets come back.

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

use core::any::TypeId;
use core::ops::Range;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU32, Ordering};

use common::{
    Joblets, NUM_PRIORITIES, NoValidateContext, TestContext, TestSettings, TestTree, add,
    add_batch, flushed_stats, num_accounted_entries, panics, variant_tests,
};
use joblet::{HAS_ASSERT_CHECKS, Joblet, Priority};

variant_tests! {
    add_and_remove,
    batch_of_one_is_a_single_add,
    batch_of_none_does_nothing,
    context_of_another_tree_panics,
    spans_several_leaves,
    fills_a_subtree_exactly,
    borrows_from_a_neighbor_subtree,
    spills_past_the_tree,
    keeps_priority_order,
    interleaves_with_single_adds,
    strands_no_work_under_concurrent_batches,
}

fn pointers_to(joblets: &Joblets, indices: Range<u32>) -> Vec<NonNull<Joblet>> {
    indices.map(|index| joblets.get(index)).collect()
}

/// Drains the tree, and checks that it returns exactly the joblets of `indices`, once each.
fn drain_each_once<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
    indices: Range<u32>,
) {
    let mut removed: Vec<_> = core::iter::from_fn(|| tree.try_remove(context))
        .map(|joblet| joblets.index_of(joblet))
        .collect();

    removed.sort_unstable();
    assert!(
        removed.into_iter().eq(indices),
        "a joblet was lost, or came back twice"
    );
}

/// Adds one batch to a new tree, checks the statistics, and drains the tree.
fn check_one_batch<S: TestSettings>(num_subtrees: u32, num_joblets: u32) {
    let joblets = Joblets::new(num_joblets);
    let tree = TestTree::<S>::new(num_subtrees).unwrap();
    let mut context = TestContext::new(&tree);

    add_batch(
        &tree,
        &mut context,
        &pointers_to(&joblets, 0..num_joblets),
        Priority::Normal.into(),
    );

    // A batch does not fill the cache of the context, so there is nothing to flush.
    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, num_joblets);
    assert_eq!(stats.num_joblets[Priority::Normal as usize], num_joblets);
    assert_eq!(
        stats.num_spilled_joblets,
        num_joblets.saturating_sub(tree.capacity())
    );
    assert_eq!(
        stats.num_free_entries,
        tree.capacity().saturating_sub(num_joblets)
    );
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    drain_each_once(&tree, &mut context, &joblets, 0..num_joblets);

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

fn add_and_remove<S: TestSettings>() {
    check_one_batch::<S>(1, 37);
}

fn batch_of_one_is_a_single_add<S: TestSettings>() {
    let joblets = Joblets::new(1);
    let joblet = joblets.get(0);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    add_batch(&tree, &mut context, &[joblet], Priority::High.into());

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 1);
    assert_eq!(stats.num_joblets[Priority::High as usize], 1);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    assert_eq!(tree.try_remove(&mut context), Some(joblet));
    assert_eq!(tree.try_remove(&mut context), None);
}

fn batch_of_none_does_nothing<S: TestSettings>() {
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    add_batch(&tree, &mut context, &[], Priority::Normal.into());

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
    assert_eq!(tree.try_remove(&mut context), None);
}

fn context_of_another_tree_panics<S: TestSettings>() {
    const NUM_JOBLETS: u32 = 8;

    // Without the validation, only the assert checks catch this: in a release build it is undefined behavior.
    if !HAS_ASSERT_CHECKS && TypeId::of::<S>() == TypeId::of::<NoValidateContext>() {
        return;
    }

    let joblets = Joblets::new(NUM_JOBLETS);
    let pointers = pointers_to(&joblets, 0..NUM_JOBLETS);
    let tree = TestTree::<S>::new(1).unwrap();
    let other_tree = TestTree::<S>::new(1).unwrap();
    let mut other_context = TestContext::new(&other_tree);

    assert!(panics(|| add_batch(
        &tree,
        &mut other_context,
        &pointers,
        Priority::Normal.into()
    )));

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());

    // The refused batch did not touch the joblets.
    let mut context = TestContext::new(&tree);
    add_batch(&tree, &mut context, &pointers, Priority::Normal.into());

    assert_eq!(tree.stats().num_total_joblets, NUM_JOBLETS);
    drain_each_once(&tree, &mut context, &joblets, 0..NUM_JOBLETS);
}

fn spans_several_leaves<S: TestSettings>() {
    check_one_batch::<S>(1, S::NUM_JOBLETS_PER_LEAF_NODE * 5 + 7);
}

fn fills_a_subtree_exactly<S: TestSettings>() {
    check_one_batch::<S>(1, TestTree::<S>::NUM_JOBLETS_PER_SUBTREE);
}

fn borrows_from_a_neighbor_subtree<S: TestSettings>() {
    check_one_batch::<S>(2, TestTree::<S>::NUM_JOBLETS_PER_SUBTREE + 100);
}

fn spills_past_the_tree<S: TestSettings>() {
    check_one_batch::<S>(1, TestTree::<S>::NUM_JOBLETS_PER_SUBTREE + 250);
}

fn keeps_priority_order<S: TestSettings>() {
    const NUM_JOBLETS_PER_BATCH: u32 = 20;
    const NUM_JOBLETS: u32 = NUM_JOBLETS_PER_BATCH * NUM_PRIORITIES as u32;

    let joblets = Joblets::new(NUM_JOBLETS);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // The least important batch first, so that the order of the adds does not pass for the order of the priorities.
    for priority in (0..NUM_PRIORITIES as u32).rev() {
        let first_index = priority * NUM_JOBLETS_PER_BATCH;
        let pointers = pointers_to(&joblets, first_index..first_index + NUM_JOBLETS_PER_BATCH);

        add_batch(&tree, &mut context, &pointers, priority);
    }

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, NUM_JOBLETS);
    assert_eq!(stats.num_joblets, [NUM_JOBLETS_PER_BATCH; _]);

    for num_removed in 0..NUM_JOBLETS {
        let index = joblets.index_of(tree.try_remove(&mut context).unwrap());

        assert_eq!(
            index / NUM_JOBLETS_PER_BATCH,
            num_removed / NUM_JOBLETS_PER_BATCH,
            "joblet {index} came out of order"
        );
    }

    assert_eq!(tree.try_remove(&mut context), None);
}

fn interleaves_with_single_adds<S: TestSettings>() {
    const NUM_ROUNDS: u32 = 64;
    const NUM_JOBLETS_PER_BATCH: u32 = 5;
    const NUM_JOBLETS_PER_ROUND: u32 = NUM_JOBLETS_PER_BATCH + 1;

    let joblets = Joblets::new(NUM_ROUNDS * NUM_JOBLETS_PER_ROUND);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // Both kinds of adds share the entry cache and the allocation hint of the context, and the drain moves the hint.
    for round in 0..NUM_ROUNDS {
        let first_index = round * NUM_JOBLETS_PER_ROUND;
        let single_index = first_index + NUM_JOBLETS_PER_BATCH;

        add_batch(
            &tree,
            &mut context,
            &pointers_to(&joblets, first_index..single_index),
            Priority::Normal.into(),
        );
        add(
            &tree,
            &mut context,
            joblets.get(single_index),
            Priority::Normal.into(),
        );

        drain_each_once(
            &tree,
            &mut context,
            &joblets,
            first_index..first_index + NUM_JOBLETS_PER_ROUND,
        );
    }

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
    assert_eq!(num_accounted_entries(&stats), tree.capacity());
}

/// One write publishes a whole batch, so a parent bit that goes missing hides all of it. The workers share one subtree
/// and drain until everything came back: a stranded batch hangs the test.
fn strands_no_work_under_concurrent_batches<S: TestSettings>() {
    const NUM_ITERATIONS: u32 = 20;
    const NUM_WORKERS: u32 = 4;
    const NUM_BATCHES_PER_WORKER: u32 = 64;
    const NUM_JOBLETS_PER_BATCH: u32 = 12;
    const NUM_JOBLETS: u32 = NUM_WORKERS * NUM_BATCHES_PER_WORKER * NUM_JOBLETS_PER_BATCH;

    for _ in 0..NUM_ITERATIONS {
        let joblets = Joblets::new(NUM_JOBLETS);
        let tree = TestTree::<S>::new(1).unwrap();

        let num_removals: Vec<_> = (0..NUM_JOBLETS).map(|_| AtomicU32::new(0)).collect();
        let num_removed = AtomicU32::new(0);

        // The threads only count, and the checks come after them: a panic in one of them would leave the others waiting.
        let try_remove = |context: &mut TestContext<'_, S>| {
            if let Some(joblet) = tree.try_remove(context) {
                num_removals[joblets.index_of(joblet) as usize].fetch_add(1, Ordering::Relaxed);
                num_removed.fetch_add(1, Ordering::Relaxed);
            }
        };

        let run_worker = |worker_index: u32| {
            let mut context = TestContext::new(&tree);

            for batch_index in 0..NUM_BATCHES_PER_WORKER {
                let first_index =
                    (worker_index * NUM_BATCHES_PER_WORKER + batch_index) * NUM_JOBLETS_PER_BATCH;

                add_batch(
                    &tree,
                    &mut context,
                    &pointers_to(&joblets, first_index..first_index + NUM_JOBLETS_PER_BATCH),
                    batch_index % NUM_PRIORITIES as u32,
                );
                try_remove(&mut context);
            }

            while num_removed.load(Ordering::Relaxed) < NUM_JOBLETS {
                try_remove(&mut context);
            }
        };

        std::thread::scope(|scope| {
            for worker_index in 1..NUM_WORKERS {
                let run_worker = &run_worker;
                scope.spawn(move || run_worker(worker_index));
            }

            run_worker(0);
        });

        assert_eq!(num_removed.load(Ordering::Relaxed), NUM_JOBLETS);
        assert!(
            num_removals
                .iter()
                .all(|count| count.load(Ordering::Relaxed) == 1),
            "a joblet was lost, or came back twice"
        );

        let stats = tree.stats();
        assert_eq!(stats.num_total_joblets, 0);
        assert_eq!(stats.num_spilled_joblets, 0);
        assert_eq!(stats.num_free_entries, tree.capacity());
        assert_eq!(num_accounted_entries(&stats), tree.capacity());
    }
}
