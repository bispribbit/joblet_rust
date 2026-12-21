//! Port of `tests/sources/test_joblet_thread_context.cpp`.
//!
//! Not ported, because the type system rules the scenario out:
//!  * "tree refuses an empty context" and "context flush does nothing without a registration": a context is always
//!    bound, and there is no tree of no subtrees to bind it to.
//!  * "tree re-registers a context against another tree" and "context initialize returns every entry it holds": a
//!    context is bound once. A new one replaces it, and the old one flushes when it is dropped.
//!  * "context flush does nothing after its tree is destroyed", "context re-registers after its tree is destroyed
//!    without returning stale entries" and "assert checks catch context generation mismatch at reused tree address": a
//!    context borrows its tree, so it cannot outlive it.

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
use core::mem::ManuallyDrop;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use common::{
    Joblets, NUM_PRIORITIES, NUM_TEST_JOBLETS, NoValidateContext, TestContext, TestSettings,
    TestTree, add, add_batch, flushed_stats, num_accounted_entries, panics, variant_tests,
};
use joblet::{HAS_ASSERT_CHECKS, Priority};

variant_tests! {
    context_of_another_tree_panics,
    two_contexts_on_one_thread,
    new_contexts_are_bound,
    registers_a_thread_at_the_index_of_the_caller,
    registers_two_threads_at_one_index,
    wraps_an_index_past_the_last_subtree,
    two_threads_alias_one_subtree,
    flush_returns_every_entry,
    drop_returns_every_entry,
    tree_drop_catches_a_leaked_context,
}

/// The number of joblets of one leaf, so that only the lanes of the contexts decide on the order.
const NUM_LEAF_JOBLETS: u32 = 64;

/// Adds one joblet and removes it again, which leaves entries in the caches of the context.
fn add_and_remove_one<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
) {
    add(tree, context, joblets.get(0), Priority::Normal.into());
    assert_eq!(tree.stats().num_total_joblets, 1);
    assert_eq!(tree.try_remove(context), Some(joblets.get(0)));
}

fn context_of_another_tree_panics<S: TestSettings>() {
    // Without the validation, only the assert checks catch this: in a release build it is undefined behavior.
    if !HAS_ASSERT_CHECKS && TypeId::of::<S>() == TypeId::of::<NoValidateContext>() {
        return;
    }

    let joblets = Joblets::new(1);
    let joblet = joblets.get(0);
    let trees = [(); 2].map(|()| TestTree::<S>::new(1).unwrap());

    for (tree, other_tree) in [(&trees[0], &trees[1]), (&trees[1], &trees[0])] {
        let mut context = TestContext::new(tree);
        let priority = Priority::Normal.into();

        assert!(panics(|| add(other_tree, &mut context, joblet, priority)));
        assert!(panics(|| add_batch(
            other_tree,
            &mut context,
            &[joblet],
            priority
        )));
        assert!(panics(|| {
            other_tree.try_remove(&mut context);
        }));
        assert!(panics(|| {
            other_tree.try_remove_masked(
                &mut context,
                TestTree::<S>::ALL_PRIORITIES_MASK,
                TestTree::<S>::ALL_SUBTREES_MASK,
            );
        }));

        assert_eq!(tree.stats().num_total_joblets, 0);
        assert_eq!(other_tree.stats().num_total_joblets, 0);

        // The refused calls touched neither the joblet nor the context.
        add_and_remove_one(tree, &mut context, &joblets);
    }
}

/// Fills a leaf of the subtree that both contexts share, and checks that they take its joblets in turns: their lanes
/// are neighbors, and move on separately.
fn check_interleaved_removals<'tree, S: TestSettings>(
    tree: &TestTree<S>,
    mut first_context: TestContext<'tree, S>,
    mut second_context: TestContext<'tree, S>,
    joblets: &Joblets,
) {
    for index in 0..NUM_LEAF_JOBLETS {
        let joblet = joblets.get(index);
        add(tree, &mut first_context, joblet, Priority::Normal.into());
    }

    for index in (0..NUM_LEAF_JOBLETS).step_by(2) {
        let first_joblet = tree.try_remove(&mut first_context).unwrap();
        let second_joblet = tree.try_remove(&mut second_context).unwrap();

        assert_eq!(joblets.index_of(first_joblet), index);
        assert_eq!(joblets.index_of(second_joblet), index + 1);
    }

    let stats = flushed_stats(tree, &mut [&mut first_context, &mut second_context]);
    assert_eq!(stats.num_total_joblets, 0);
}

fn two_contexts_on_one_thread<S: TestSettings>() {
    let joblets = Joblets::new(NUM_LEAF_JOBLETS);
    let tree = TestTree::<S>::new(1).unwrap();

    let first_context = TestContext::new(&tree);
    let second_context = TestContext::new(&tree);

    check_interleaved_removals(&tree, first_context, second_context, &joblets);
}

fn new_contexts_are_bound<S: TestSettings>() {
    let joblets = Joblets::new(2);
    let tree = TestTree::<S>::new(2).unwrap();

    let mut contexts = [TestContext::new(&tree), TestContext::with_subtree(&tree, 1)];

    for (index, context) in (0..).zip(&mut contexts) {
        add(&tree, context, joblets.get(index), Priority::Normal.into());
    }

    // Each context finds its own joblet, because it looks in its own subtree first.
    for (index, context) in (0..2).zip(&mut contexts).rev() {
        assert_eq!(tree.try_remove(context), Some(joblets.get(index)));
    }

    for context in &mut contexts {
        context.flush();
    }

    assert_eq!(tree.stats().num_total_joblets, 0);
}

fn registers_a_thread_at_the_index_of_the_caller<S: TestSettings>() {
    const NUM_SUBTREES: u32 = 4;

    let joblets = Joblets::new(NUM_SUBTREES);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();

    // In descending order: a round robin would bind them the other way around.
    let mut contexts: Vec<_> = (0..NUM_SUBTREES)
        .rev()
        .map(|index| {
            let mut context = TestContext::with_subtree(&tree, index);
            assert_eq!(context.subtree_index(), index);
            add(
                &tree,
                &mut context,
                joblets.get(index),
                Priority::Normal.into(),
            );
            (index, context)
        })
        .collect();

    // The explicit indices did not advance the round robin, so it starts at subtree 0.
    let mut round_robin_context = TestContext::new(&tree);
    assert_eq!(
        tree.try_remove(&mut round_robin_context),
        Some(joblets.get(0))
    );

    for (index, context) in contexts.iter_mut().rev().skip(1) {
        assert_eq!(tree.try_remove(context), Some(joblets.get(*index)));
    }

    drop(contexts);
    drop(round_robin_context);

    assert_eq!(tree.stats().num_total_joblets, 0);
}

fn registers_two_threads_at_one_index<S: TestSettings>() {
    let joblets = Joblets::new(NUM_LEAF_JOBLETS);
    let tree = TestTree::<S>::new(2).unwrap();

    // The same subtree and the same lane.
    let mut contexts = [(); 2].map(|()| TestContext::with_subtree(&tree, 1));

    for index in 0..NUM_LEAF_JOBLETS {
        let joblet = joblets.get(index);
        add(&tree, &mut contexts[0], joblet, Priority::Normal.into());
    }

    let mut removed: Vec<_> = (0..NUM_LEAF_JOBLETS)
        .map(|index| {
            let joblet = tree.try_remove(&mut contexts[index as usize % 2]).unwrap();
            joblets.index_of(joblet)
        })
        .collect();

    removed.sort_unstable();
    assert!(removed.into_iter().eq(0..NUM_LEAF_JOBLETS));

    drop(contexts);
    assert_eq!(tree.stats().num_total_joblets, 0);
}

fn wraps_an_index_past_the_last_subtree<S: TestSettings>() {
    let joblets = Joblets::new(NUM_LEAF_JOBLETS);
    let tree = TestTree::<S>::new(2).unwrap();

    // Index 2 wraps to subtree 0, one lane further.
    let first_context = TestContext::with_subtree(&tree, 0);
    let second_context = TestContext::with_subtree(&tree, 2);

    check_interleaved_removals(&tree, first_context, second_context, &joblets);
}

fn two_threads_alias_one_subtree<S: TestSettings>() {
    const NUM_ITERATIONS: u32 = 100;
    const NUM_MISSES_BEFORE_GIVING_UP: u32 = 1024;

    let capacity = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    for _ in 0..NUM_ITERATIONS {
        let joblets = Joblets::new(NUM_TEST_JOBLETS);
        let refill = Joblets::new(capacity);
        let tree = TestTree::<S>::new(1).unwrap();
        let mut main_context = TestContext::new(&tree);

        assert_eq!(tree.stats().num_subtrees, 1);

        let num_removals: Vec<_> = (0..NUM_TEST_JOBLETS).map(|_| AtomicU32::new(0)).collect();
        let count_removal = |joblet| {
            num_removals[joblets.index_of(joblet) as usize].fetch_add(1, Ordering::Relaxed);
        };
        let is_producer_done = AtomicBool::new(false);

        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut context = TestContext::new(&tree);

                for index in 0..NUM_TEST_JOBLETS {
                    let priority = index % NUM_PRIORITIES as u32;
                    add(&tree, &mut context, joblets.get(index), priority);
                }

                is_producer_done.store(true, Ordering::Release);
            });

            scope.spawn(|| {
                let mut context = TestContext::new(&tree);
                let mut num_misses = 0;

                // A miss proves nothing while the producer runs, so only the ones after that count.
                while num_misses < NUM_MISSES_BEFORE_GIVING_UP {
                    if let Some(joblet) = tree.try_remove(&mut context) {
                        num_misses = 0;
                        count_removal(joblet);
                    } else if is_producer_done.load(Ordering::Acquire) {
                        num_misses += 1;
                    }
                }
            });
        });

        while let Some(joblet) = tree.try_remove(&mut main_context) {
            count_removal(joblet);
        }

        assert!(
            num_removals
                .iter()
                .all(|count| count.load(Ordering::Relaxed) == 1),
            "a joblet was lost, or came back twice"
        );
        assert_eq!(tree.stats().num_total_joblets, 0);

        // Fill the subtree: that takes every entry, so none was lost.
        main_context.flush();

        for index in 0..capacity {
            let joblet = refill.get(index);
            add(&tree, &mut main_context, joblet, Priority::Normal.into());
        }

        let stats = tree.stats();
        assert_eq!(stats.num_total_joblets, capacity);
        assert_eq!(stats.num_spilled_joblets, 0);

        while tree.try_remove(&mut main_context).is_some() {}

        assert_eq!(tree.stats().num_total_joblets, 0);
    }
}

fn flush_returns_every_entry<S: TestSettings>() {
    let joblets = Joblets::new(1);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // The first add takes several entries. Only one of them holds the joblet, and the context keeps the others.
    add(&tree, &mut context, joblets.get(0), Priority::Normal.into());
    assert!(tree.stats().num_free_entries < tree.capacity() - 1);
    assert_eq!(tree.try_remove(&mut context), Some(joblets.get(0)));

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    // There is nothing left to return.
    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

fn drop_returns_every_entry<S: TestSettings>() {
    let joblets = Joblets::new(1);
    let tree = TestTree::<S>::new(1).unwrap();

    {
        let mut context = TestContext::new(&tree);
        add_and_remove_one(&tree, &mut context, &joblets);
        assert!(tree.stats().num_free_entries < tree.capacity());
    }

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

/// Port of "assert checks catch tree destruction with unflushed contexts". Only a leaked context can miss its flush.
fn tree_drop_catches_a_leaked_context<S: TestSettings>() {
    let joblets = Joblets::new(1);

    let drop_tree_with_leaked_context =
        |use_context: fn(&TestTree<S>, &mut TestContext<'_, S>, &Joblets)| {
            let tree = TestTree::<S>::new(1).unwrap();
            let mut context = ManuallyDrop::new(TestContext::new(&tree));

            use_context(&tree, &mut context, &joblets);
            panics(|| drop(tree))
        };

    assert_eq!(
        drop_tree_with_leaked_context(add_and_remove_one),
        HAS_ASSERT_CHECKS
    );
    assert_eq!(
        drop_tree_with_leaked_context(|tree, context, joblets| {
            context.flush();
            add_and_remove_one(tree, context, joblets);
        }),
        HAS_ASSERT_CHECKS
    );

    // C++ traps here too, because the address of the tree could be reused. Here the context cannot be used again, and
    // it holds nothing.
    assert!(!drop_tree_with_leaked_context(|_, _, _| {}));
}
