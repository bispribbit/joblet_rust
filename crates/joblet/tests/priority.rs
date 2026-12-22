// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_priority.cpp`.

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
    Joblets, TestContext, TestSettings, TestTree, add, add_range, assert_empty, variant_tests,
};
use joblet::Priority;

variant_tests! {
    ordering_across_subtrees,
    ordering_with_work_spread_over_many_subtrees,
}

/// Drains the tree and checks that the joblets come back once each, the ones for which `is_realtime` holds first.
fn drain_in_order<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
    num_realtime: u32,
    is_realtime: impl Fn(u32) -> bool,
) {
    let mut num_removed = 0;

    while let Some(joblet) = tree.try_remove(context) {
        assert_eq!(
            is_realtime(joblets.index_of(joblet)),
            num_removed < num_realtime,
            "joblet {num_removed} came out of order"
        );
        num_removed += 1;
    }

    assert_eq!(num_removed, joblets.len(), "removed joblets");
}

fn ordering_across_subtrees<S: TestSettings>() {
    // One leaf of joblets per priority, in one array: the index tells the priority.
    const NUM_JOBLETS: u32 = 64;

    // Both placements of the consumer on two subtrees. When it owns the subtree with the low priority work, it must
    // skip its local work and steal the realtime work through the root. When it owns the one with the realtime work, it
    // drains that first and then steals.
    // Contexts bind round robin, from subtree 0 of every tree, so the three of them land on subtrees 0, 1 and 0:
    // whether this one is created before or after the workers selects the subtree that it owns.
    for owns_realtime_subtree in [false, true] {
        let joblets = Joblets::new(NUM_JOBLETS * 2);
        let tree = TestTree::<S>::new(2).unwrap();

        let early_context = owns_realtime_subtree.then(|| TestContext::new(&tree));

        // One worker after the other, so that they get different subtrees.
        for (first_index, priority) in [(0, Priority::Low), (NUM_JOBLETS, Priority::Realtime)] {
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let mut context = TestContext::new(&tree);

                    for index in 0..NUM_JOBLETS {
                        let joblet = joblets.get(first_index + index);
                        add(&tree, &mut context, joblet, priority.into());
                    }
                });
            });
        }

        let mut main_context = early_context.unwrap_or_else(|| TestContext::new(&tree));

        let stats = tree.stats();
        assert_eq!(stats.num_total_joblets, NUM_JOBLETS * 2);
        assert_eq!(stats.num_joblets[Priority::Realtime as usize], NUM_JOBLETS);
        assert_eq!(stats.num_joblets[Priority::Low as usize], NUM_JOBLETS);

        // The priority order holds for the whole tree: every realtime joblet leaves before any low one, whichever
        // subtree the consumer owns.
        drain_in_order(&tree, &mut main_context, &joblets, NUM_JOBLETS, |index| {
            index >= NUM_JOBLETS
        });

        assert_eq!(tree.stats().num_total_joblets, 0);
    }
}

/// Realtime work in four subtrees, so that the scan of the root has to visit several subtrees at the same priority
/// before it drops to the low one.
fn ordering_with_work_spread_over_many_subtrees<S: TestSettings>() {
    const NUM_SUBTREES: u32 = 5;
    const NUM_REALTIME_SUBTREES: u32 = 4;
    const NUM_LOW_JOBLETS: u32 = 128;
    const NUM_REALTIME_JOBLETS: u32 = NUM_REALTIME_SUBTREES * 128;

    let joblets = Joblets::new(NUM_LOW_JOBLETS + NUM_REALTIME_JOBLETS);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();

    let mut contexts: Vec<_> = (0..NUM_SUBTREES).map(|_| TestContext::new(&tree)).collect();

    // The consumer owns subtree 0, which holds only low priority work: a drain of the local work first would show.
    // Every realtime joblet comes from another subtree, through the root.
    add_range(
        &tree,
        &mut contexts[0],
        &joblets,
        0..NUM_LOW_JOBLETS,
        Priority::Low,
    );

    // The realtime joblets go to subtrees 1 to 4.
    for index in 0..NUM_REALTIME_JOBLETS {
        let context = &mut contexts[1 + (index % NUM_REALTIME_SUBTREES) as usize];
        let joblet = joblets.get(NUM_LOW_JOBLETS + index);
        add(&tree, context, joblet, Priority::Realtime.into());
    }

    let stats = tree.stats();
    assert_eq!(
        stats.num_joblets[Priority::Realtime as usize],
        NUM_REALTIME_JOBLETS
    );
    assert_eq!(stats.num_joblets[Priority::Low as usize], NUM_LOW_JOBLETS);
    assert_eq!(stats.num_spilled_joblets, 0);

    // Every realtime joblet of the four subtrees has to come out before the first low one.
    drain_in_order(
        &tree,
        &mut contexts[0],
        &joblets,
        NUM_REALTIME_JOBLETS,
        |index| index >= NUM_LOW_JOBLETS,
    );

    assert_empty(&tree, &mut contexts);
}
