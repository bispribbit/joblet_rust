// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_tree_bulk_steal.cpp`.
//!
//! Every test case is ported.
//!
//! A thief that loses a reservation claims a run of joblets from one leaf, and moves what it does not run into its own
//! subtree. Only contention triggers that, so every test has several thieves on one victim, and checks the entries as
//! well as the joblets, to catch entries that are lost or duplicated.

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

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use common::{
    Joblets, Tally, TestContext, TestSettings, TestTree, add, add_range, assert_empty,
    variant_tests, wait_for_all,
};
use joblet::Priority;

variant_tests! {
    moves_work_into_the_subtrees_of_the_thieves,
    returns_what_it_cannot_seat,
    strands_no_work_with_many_thieves,
}

/// Far above the number of leaves with work that a bulk steal asks for.
const NUM_LEAVES: u32 = 64;

/// Removes every joblet of the tally, with one thread per context.
///
/// A bulk steal guarantees which joblets come back, and not in which order, so the tally only counts.
fn drain_with_thieves<S: TestSettings>(
    tree: &TestTree<S>,
    contexts: &mut [TestContext<'_, S>],
    tally: &Tally<'_>,
) {
    let num_thieves = contexts.len();
    let num_ready = AtomicU32::new(0);
    let num_ready = &num_ready;

    std::thread::scope(|scope| {
        for context in contexts {
            scope.spawn(move || {
                // They start together, or the first one drains the tree alone.
                wait_for_all(num_ready, num_thieves as u32);

                // A removal is best effort, so try again after a miss.
                while tally.num_removed() < tally.num_joblets() {
                    if let Some(joblet) = tree.try_remove(context) {
                        tally.record(joblet);
                    }
                }
            });
        }
    });
}

fn moves_work_into_the_subtrees_of_the_thieves<S: TestSettings>() {
    const NUM_THIEVES: u32 = 3;

    let joblets = Joblets::new(NUM_LEAVES * S::NUM_JOBLETS_PER_LEAF_NODE);
    let tree = TestTree::<S>::new(NUM_THIEVES + 1).unwrap();
    let mut producer = TestContext::with_subtree(&tree, 0);

    // All of the joblets are in subtree 0, so that every thief contends for the same victim.
    add_range(
        &tree,
        &mut producer,
        &joblets,
        0..joblets.len(),
        Priority::Normal,
    );

    let mut thieves: Vec<_> = (1..=NUM_THIEVES)
        .map(|subtree_index| TestContext::with_subtree(&tree, subtree_index))
        .collect();
    let tally = Tally::new(&joblets);

    drain_with_thieves(&tree, &mut thieves, &tally);
    tally.assert_complete();

    drop((thieves, producer));
    assert_empty(&tree, []);
}

fn returns_what_it_cannot_seat<S: TestSettings>() {
    const NUM_THIEVES: u32 = 2;

    let num_per_thief = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_normal = NUM_THIEVES * num_per_thief;

    let joblets = Joblets::new(num_normal + NUM_LEAVES * S::NUM_JOBLETS_PER_LEAF_NODE);
    let tree = TestTree::<S>::new(NUM_THIEVES + 1).unwrap();
    let mut producer = TestContext::with_subtree(&tree, 0);
    let mut thieves: Vec<_> = (1..=NUM_THIEVES)
        .map(|subtree_index| TestContext::with_subtree(&tree, subtree_index))
        .collect();

    // No entry is free at home: the rest of a stolen run has to go back to the leaf it came from.
    for index in 0..num_normal {
        let thief = &mut thieves[(index / num_per_thief) as usize];
        add(&tree, thief, joblets.get(index), Priority::Normal.into());
    }

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, num_normal);
    assert_eq!(stats.num_spilled_joblets, 0);

    // More important than the work at home, so the thieves steal first.
    add_range(
        &tree,
        &mut producer,
        &joblets,
        num_normal..joblets.len(),
        Priority::High,
    );

    let tally = Tally::new(&joblets);

    // Both thieves run at the same time, so that they contend for subtree 0 and have to roll their bulk steals back.
    drain_with_thieves(&tree, &mut thieves, &tally);
    tally.assert_complete();

    drop((thieves, producer));
    assert_empty(&tree, []);
}

/// Feeds subtree 0 again and again, while seven thieves drain it and move runs into their own subtrees.
fn strands_no_work_with_many_thieves<S: TestSettings>() {
    const NUM_THIEVES: u32 = 7;
    const NUM_ITERATIONS: u32 = 64;
    const NUM_JOBLETS: u32 = 1024;

    let joblets = Joblets::new(NUM_JOBLETS);
    let tree = TestTree::<S>::new(NUM_THIEVES + 1).unwrap();
    let mut producer = TestContext::with_subtree(&tree, 0);

    let tally = Tally::new(&joblets);
    let is_done = AtomicBool::new(false);

    let run_thief = |subtree_index| {
        let mut context = TestContext::with_subtree(&tree, subtree_index);

        while !is_done.load(Ordering::Relaxed) {
            if let Some(joblet) = tree.try_remove(&mut context) {
                tally.record(joblet);
            }
        }
    };

    // The joblets whose count is wrong after each iteration, checked once the thieves are gone.
    let mut num_wrong = 0;

    std::thread::scope(|scope| {
        for subtree_index in 1..=NUM_THIEVES {
            scope.spawn(move || run_thief(subtree_index));
        }

        for iteration in 1..=NUM_ITERATIONS {
            // All of them into subtree 0, so that enough leaves hold work for a bulk steal.
            add_range(
                &tree,
                &mut producer,
                &joblets,
                0..NUM_JOBLETS,
                Priority::Normal,
            );

            // Hangs if a bulk steal strands a joblet.
            while tally.num_removed() < iteration * NUM_JOBLETS {
                std::thread::yield_now();
            }

            num_wrong += tally.num_not_removed(iteration);
        }

        is_done.store(true, Ordering::Relaxed);
    });

    assert_eq!(num_wrong, 0);
    assert_eq!(tally.num_unknown(), 0);

    // Every entry that the joblets moved through is back in the tree.
    assert_empty(&tree, [&mut producer]);
}
