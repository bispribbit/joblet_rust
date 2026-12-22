// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_tree_spill.cpp`.
//!
//! The tests of `allocation.rs` stop at the last free entry. These tests add work past the capacity of a tree, where an
//! add has to evict less important work or to park a joblet on a spill list. The eviction counts are checked with the
//! feature `eviction_stats`, as in the C++ library.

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

use common::{
    Joblets, NUM_PRIORITIES, TestContext, TestSettings, TestTree, add, add_range,
    assert_each_removed_once, assert_empty, assert_full, drain, num_accounted_entries,
    variant_tests,
};
use joblet::Priority;

variant_tests! {
    spills_and_recovers_single_threaded,
    evicts_lower_priority_work_when_full,
    spill_list_integrity_multi_threaded,
    spills_and_evicts_across_subtrees,
    spills_rather_than_evicting_across_subtrees,
}

#[cfg_attr(
    not(feature = "eviction_stats"),
    expect(
        clippy::missing_const_for_fn,
        reason = "the body depends on the feature"
    )
)]
fn assert_num_evictions<S: TestSettings>(tree: &TestTree<S>, num_evictions: u64) {
    #[cfg(feature = "eviction_stats")]
    assert_eq!(tree.stats().num_evictions, num_evictions);

    #[cfg(not(feature = "eviction_stats"))]
    let _: (&TestTree<S>, u64) = (tree, num_evictions);
}

fn spills_and_recovers_single_threaded<S: TestSettings>() {
    const NUM_SPILLED: u32 = 512;

    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_joblets = num_resident + NUM_SPILLED;

    let joblets = Joblets::new(num_joblets);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // One subtree has no neighbour to borrow from, and one priority has nothing to evict.
    add_range(
        &tree,
        &mut context,
        &joblets,
        0..num_joblets,
        Priority::Normal,
    );

    let stats = tree.stats();
    assert_eq!(stats.num_subtrees, 1);
    assert_eq!(stats.num_joblets[Priority::Normal as usize], num_joblets);
    // Every entry holds a joblet, and the spilled ones hold none, so the accounted entries are still the capacity of
    // the tree.
    assert_full(&tree, NUM_SPILLED);
    assert_num_evictions(&tree, 0);

    // Every joblet comes back once, whether it spilled or not. In any order, which is not promised for spilled joblets:
    // `spill_order.rs` checks the one within a priority.
    assert_each_removed_once(drain(&tree, &mut context, &joblets), 0..num_joblets);

    // A removal hands its entry straight to a spilled joblet, rather than releasing it. If that lost the entry, the
    // counts of the joblets would still match, and only the free entries would tell. The flush returns the entries that
    // the drain left in the cache of the context, which count neither as free nor as taken.
    assert_empty(&tree, [&mut context]);

    // A lost entry makes this spill early, and a duplicate one overwrites a resident joblet.
    add_range(
        &tree,
        &mut context,
        &joblets,
        0..num_resident,
        Priority::Normal,
    );

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, num_resident);
    assert_eq!(stats.num_spilled_joblets, 0);

    assert_each_removed_once(drain(&tree, &mut context, &joblets), 0..num_resident);
}

fn evicts_lower_priority_work_when_full<S: TestSettings>() {
    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_resident + 1);
    let late_joblet = joblets.get(num_resident);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // Low work fills the tree, so that the realtime joblet has to evict a resident one: it takes an entry, and a low
    // joblet moves to the spill list.
    add_range(
        &tree,
        &mut context,
        &joblets,
        0..num_resident,
        Priority::Low,
    );
    add(&tree, &mut context, late_joblet, Priority::Realtime.into());

    assert_full(&tree, 1);
    let stats = tree.stats();
    assert_eq!(stats.num_joblets[Priority::Realtime as usize], 1);
    assert_eq!(stats.num_joblets[Priority::Low as usize], num_resident);

    // The counts above also match when the realtime joblet itself spilled.
    assert_num_evictions(&tree, 1);

    // The realtime joblet comes back first.
    let removed = drain(&tree, &mut context, &joblets);
    assert_eq!(removed.first(), Some(&num_resident));
    assert_each_removed_once(removed, 0..num_resident + 1);
    assert_empty(&tree, [&mut context]);

    // The other way around: only more important work is resident, so the late joblet has to spill.
    add_range(
        &tree,
        &mut context,
        &joblets,
        0..num_resident,
        Priority::Realtime,
    );
    add(&tree, &mut context, late_joblet, Priority::Low.into());

    assert_full(&tree, 1);
    let stats = tree.stats();
    assert_eq!(stats.num_joblets[Priority::Realtime as usize], num_resident);
    assert_eq!(stats.num_joblets[Priority::Low as usize], 1);

    // The low joblet spilled without an eviction. The count covers the life of the tree, so it stays at 1.
    assert_num_evictions(&tree, 1);

    // The first removal gives the late joblet an entry, but at its own priority, so it comes back last.
    let removed = drain(&tree, &mut context, &joblets);
    assert_eq!(removed.last(), Some(&num_resident));
    assert_each_removed_once(removed, 0..num_resident + 1);

    // A new tree starts at 0.
    assert_num_evictions(&TestTree::<S>::new(1).unwrap(), 0);
}

fn spill_list_integrity_multi_threaded<S: TestSettings>() {
    const NUM_ITERATIONS: u32 = 20;
    const NUM_THREADS: u32 = 4;
    const NUM_MISSES_BEFORE_GIVING_UP: u32 = 1024;

    // Twice the capacity of the only subtree, so that half of the joblets spill and all threads fight for one claim.
    // The mixed priorities make adds evict, which races their reservations against each other.
    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_adds_per_thread = num_resident * 2 / NUM_THREADS;
    let num_joblets = NUM_THREADS * num_adds_per_thread;

    // Repeated, because a race may not show in every run.
    for _ in 0..NUM_ITERATIONS {
        let joblets = Joblets::new(num_joblets);
        let refill = Joblets::new(num_resident);
        let tree = TestTree::<S>::new(1).unwrap();
        let mut main_context = TestContext::new(&tree);

        // Fill first and drain later: with removals in between the tree would never be full, and nothing would spill or
        // contend for the claim.
        std::thread::scope(|scope| {
            for thread_index in 0..NUM_THREADS {
                let (tree, joblets) = (&tree, &joblets);

                scope.spawn(move || {
                    let mut context = TestContext::new(tree);

                    for index in 0..num_adds_per_thread {
                        let joblet = joblets.get(thread_index * num_adds_per_thread + index);
                        add(tree, &mut context, joblet, index % NUM_PRIORITIES as u32);
                    }
                });
            }
        });

        // No joblet gets lost when the tree overflows. The threads returned their cached entries when they ended. Those
        // stay free, and as many joblets more are on the spill lists.
        let stats = tree.stats();
        assert_eq!(stats.num_total_joblets, num_joblets);
        assert!(stats.num_free_entries <= NUM_THREADS * TestTree::<S>::NUM_CACHED_FREE_ENTRIES);
        assert_eq!(
            stats.num_spilled_joblets,
            num_joblets - (num_resident - stats.num_free_entries)
        );
        assert_eq!(num_accounted_entries(&stats), tree.capacity());

        let mut removed = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..NUM_THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        let mut context = TestContext::new(&tree);
                        let mut removed = Vec::new();

                        while let Some(joblet) = (0..NUM_MISSES_BEFORE_GIVING_UP)
                            .find_map(|_| tree.try_remove(&mut context))
                        {
                            removed.push(joblets.index_of(joblet));
                        }

                        removed
                    })
                })
                .collect();

            workers
                .into_iter()
                .flat_map(|worker| worker.join().unwrap())
                .collect::<Vec<_>>()
        });

        // The workers are done, so this thread takes what they left.
        removed.extend(drain(&tree, &mut main_context, &joblets));
        assert_each_removed_once(removed, 0..num_joblets);

        let stats = tree.stats();
        assert_eq!(stats.num_total_joblets, 0);
        assert_eq!(stats.num_spilled_joblets, 0);

        // An entry that got lost on the way to a spilled joblet does not show in the counts above, but makes this spill
        // early.
        main_context.flush();
        add_range(
            &tree,
            &mut main_context,
            &refill,
            0..num_resident,
            Priority::Normal,
        );

        let stats = tree.stats();
        assert_eq!(stats.num_total_joblets, num_resident);
        assert_eq!(stats.num_spilled_joblets, 0);

        drain(&tree, &mut main_context, &refill);
    }
}

/// Fills every subtree with joblets of one priority: context N adds the Nth run of a subtree's worth of joblets.
fn fill_subtrees<S: TestSettings>(
    tree: &TestTree<S>,
    contexts: &mut [TestContext<'_, S>],
    joblets: &Joblets,
    priorities: &[Priority],
) {
    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    for ((first_index, context), &priority) in (0..)
        .step_by(num_resident as usize)
        .zip(contexts)
        .zip(priorities)
    {
        let indices = first_index..first_index + num_resident;
        add_range(tree, context, joblets, indices, priority);
    }

    assert_full(tree, 0);
}

/// Drains the full tree through the first context, checks that the priorities come back in order, and refills it.
///
/// `priorities` holds the priority of every run of joblets that [`fill_subtrees`] added, and then the one of the rest.
fn drain_in_order_and_refill<S: TestSettings>(
    tree: &TestTree<S>,
    contexts: &mut [TestContext<'_, S>],
    joblets: &Joblets,
    priorities: &[Priority],
) {
    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let priority_of = |&index: &u32| priorities[(index / num_resident) as usize];

    // A spilled joblet gets an entry at its own priority, so it comes back in the band of that priority.
    let removed = drain(tree, &mut contexts[0], joblets);
    assert!(removed.iter().map(priority_of).is_sorted());
    assert_each_removed_once(removed, 0..joblets.len());

    assert_empty(tree, &mut *contexts);

    // An entry given to a joblet of another subtree stays an entry of its own subtree: every subtree fits its share.
    let refill_priorities = vec![Priority::Normal; contexts.len()];
    fill_subtrees(tree, contexts, joblets, &refill_priorities);
    drain(tree, &mut contexts[0], joblets);
}

/// With one subtree, no removal has to look for spilled work in another one, or hands its entry to a joblet of another
/// one. Here each of three subtrees has one priority, so that the drain through the realtime one has to do both.
fn spills_and_evicts_across_subtrees<S: TestSettings>() {
    const NUM_SUBTREES: u32 = 3;
    const NUM_EVICTING_ADDS: u32 = 64;
    const PRIORITIES: [Priority; 4] = [
        Priority::Realtime,
        Priority::Normal,
        Priority::Low,
        Priority::High,
    ];

    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_joblets = NUM_SUBTREES * num_resident + NUM_EVICTING_ADDS;

    let joblets = Joblets::new(num_joblets);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
    // Contexts bind in the order of their creation, so to the subtrees 0, 1 and 2.
    let mut contexts: Vec<_> = (0..NUM_SUBTREES).map(|_| TestContext::new(&tree)).collect();

    assert_eq!(tree.stats().num_subtrees, NUM_SUBTREES);
    // Each context fills its own subtree exactly, so that no add borrows an entry and every subtree holds one priority.
    fill_subtrees(&tree, &mut contexts, &joblets, &PRIORITIES);

    // An add evicts in its own subtree only: these find no entry to borrow, and displace normal work of subtree 1 onto
    // its spill list, although the low work of subtree 2 is less important.
    let evicting_adds = NUM_SUBTREES * num_resident..num_joblets;
    add_range(
        &tree,
        &mut contexts[1],
        &joblets,
        evicting_adds,
        Priority::High,
    );

    // The tree stays full. A spilled joblet counts at its own priority, like a resident one.
    assert_full(&tree, NUM_EVICTING_ADDS);
    assert_eq!(
        tree.stats().num_joblets,
        [num_resident, NUM_EVICTING_ADDS, num_resident, num_resident]
    );
    assert_num_evictions(&tree, NUM_EVICTING_ADDS.into());

    // Subtree 0 has no spilled joblets, so its context has to find the ones of subtree 1, or they are stranded. They
    // come back with the other normal work.
    drain_in_order_and_refill(&tree, &mut contexts, &joblets, &PRIORITIES);
}

/// An eviction only displaces work in the subtree of the context that adds. `docs/details/spill_list.md` of the C++
/// library explains why.
fn spills_rather_than_evicting_across_subtrees<S: TestSettings>() {
    const NUM_SUBTREES: u32 = 2;
    const NUM_SPILLING_ADDS: u32 = 64;
    const PRIORITIES: [Priority; 3] = [Priority::High, Priority::Low, Priority::Normal];

    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_joblets = NUM_SUBTREES * num_resident + NUM_SPILLING_ADDS;

    let joblets = Joblets::new(num_joblets);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
    let mut contexts: Vec<_> = (0..NUM_SUBTREES).map(|_| TestContext::new(&tree)).collect();

    // Subtree 0 gets only high work, and subtree 1 only low work.
    fill_subtrees(&tree, &mut contexts, &joblets, &PRIORITIES);

    // Subtree 0 has no free entry and holds nothing less important, and the low work of subtree 1 is out of reach. So
    // these have to spill.
    let spilling_adds = NUM_SUBTREES * num_resident..num_joblets;
    add_range(
        &tree,
        &mut contexts[0],
        &joblets,
        spilling_adds,
        Priority::Normal,
    );

    assert_full(&tree, NUM_SPILLING_ADDS);
    assert_eq!(
        tree.stats().num_joblets,
        [0, num_resident, NUM_SPILLING_ADDS, num_resident]
    );

    // Only this tells a spill from an eviction in subtree 1: all other counts and the order of the removals are the
    // same.
    assert_num_evictions(&tree, 0);

    // Each removal hands its entry to a spilled normal joblet at its own priority, so these come back before the low
    // ones.
    drain_in_order_and_refill(&tree, &mut contexts, &joblets, &PRIORITIES);
}
