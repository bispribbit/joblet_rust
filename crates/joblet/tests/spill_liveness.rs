//! Port of `tests/sources/test_joblet_tree_spill_liveness.cpp`.
//!
//! Workers that remove joblets and add them back keep a tree over its capacity. No spilled joblet may stay behind.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::missing_assert_message,
    clippy::unwrap_used,
    reason = "generic test bodies, like the #[test] functions that these lints leave alone: a panic fails the test"
)]

mod common;

use common::{
    Joblets, TestContext, TestSettings, TestTree, add, flushed_stats, num_accounted_entries,
    variant_tests,
};
use joblet::Priority;

variant_tests! {
    drain_list_reaches_every_joblet_under_a_multi_threaded_backlog,
    strands_no_spilled_joblet_when_a_spill_count_crosses_zero,
}

const NUM_SUBTREES: u32 = 4;
const NUM_THREADS: u32 = 8;
const NUM_REMOVALS_PER_THREAD: u32 = 100_000;
const NUM_MISSES_BEFORE_GIVING_UP: u32 = 1024;

/// Adds the share of one thread.
fn add_share<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
    thread_index: u32,
) {
    let num_adds = joblets.len() / NUM_THREADS;

    for index in thread_index * num_adds..(thread_index + 1) * num_adds {
        add(tree, context, joblets.get(index), Priority::Normal.into());
    }
}

/// Removes joblets and adds them back, and returns the index of every joblet that it removed.
fn churn<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
) -> Vec<u32> {
    (0..NUM_REMOVALS_PER_THREAD)
        .map(|_| {
            // The tree is never empty here, but a removal is best effort: another thread can win what it saw.
            let joblet = (0..NUM_MISSES_BEFORE_GIVING_UP)
                .find_map(|_| tree.try_remove(context))
                .expect("a tree with work keeps missing");

            let index = joblets.index_of(joblet);
            add(tree, context, joblet, Priority::Normal.into());
            index
        })
        .collect()
}

/// Drains the tree with one context, which finds everything unless a spill list is stranded.
fn drain_completely<S: TestSettings>(tree: &TestTree<S>, joblets: &Joblets) {
    let mut context = TestContext::new(tree);

    let num_removed = core::iter::from_fn(|| tree.try_remove(&mut context)).count();
    assert_eq!(num_removed, joblets.len() as usize);

    let stats = flushed_stats(tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

/// More workers than subtrees, all of them over capacity: consumers also run into the claims of their neighbours.
fn drain_list_reaches_every_joblet_under_a_multi_threaded_backlog<S: TestSettings>() {
    const NUM_PERMANENTLY_SPILLED: u32 = 4096;

    let tree_capacity = NUM_SUBTREES * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let joblets = Joblets::new(tree_capacity + NUM_PERMANENTLY_SPILLED);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
    assert!(joblets.len().is_multiple_of(NUM_THREADS));

    // A context returns its cached entries when its thread ends, and as many joblets more are on the spill lists.
    let check_backlog = |max_free_entries: u32| {
        let stats = tree.stats();

        assert_eq!(stats.num_total_joblets, joblets.len());
        assert!(stats.num_free_entries <= max_free_entries);
        assert_eq!(
            stats.num_spilled_joblets,
            NUM_PERMANENTLY_SPILLED + stats.num_free_entries
        );
        assert_eq!(num_accounted_entries(&stats), tree.capacity());
    };

    std::thread::scope(|scope| {
        for thread_index in 0..NUM_THREADS {
            let (tree, joblets) = (&tree, &joblets);

            scope.spawn(move || {
                add_share(tree, &mut TestContext::new(tree), joblets, thread_index);
            });
        }
    });

    check_backlog(NUM_THREADS * TestTree::<S>::NUM_CACHED_FREE_ENTRIES);

    let mut seen = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..NUM_THREADS)
            .map(|_| scope.spawn(|| churn(&tree, &mut TestContext::new(&tree), &joblets)))
            .collect();

        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(seen.len() as u32, NUM_THREADS * NUM_REMOVALS_PER_THREAD);

    // A stack would bury the oldest spilled joblets.
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), joblets.len() as usize, "distinct joblets");

    // A context holds the entries of up to two leaves: one per cache.
    check_backlog(NUM_THREADS * 2 * S::NUM_JOBLETS_PER_LEAF_NODE);

    drain_completely(&tree, &joblets);
}

/// One spilled joblet per thread, so that the spill counts cross zero all the time.
///
/// A drain that empties the spill lists of a subtree clears its bits in the parent, and has to restore them when a
/// push raced with that. Otherwise the bit stays clear over a count that is not zero.
fn strands_no_spilled_joblet_when_a_spill_count_crosses_zero<S: TestSettings>() {
    const NUM_SPILLED_PER_THREAD: u32 = 1;

    let num_adds_per_thread = NUM_SUBTREES * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE / NUM_THREADS
        + NUM_SPILLED_PER_THREAD;

    let joblets = Joblets::new(num_adds_per_thread * NUM_THREADS);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();

    // Two threads per subtree. The contexts keep their caches from the fill to the churn.
    let mut contexts: Vec<_> = (0..NUM_THREADS).map(|_| TestContext::new(&tree)).collect();

    std::thread::scope(|scope| {
        for (thread_index, context) in (0..).zip(&mut contexts) {
            let (tree, joblets) = (&tree, &joblets);
            scope.spawn(move || add_share(tree, context, joblets, thread_index));
        }
    });

    std::thread::scope(|scope| {
        for context in &mut contexts {
            scope.spawn(|| churn(&tree, context, &joblets));
        }
    });

    drop(contexts);
    drain_completely(&tree, &joblets);
}
