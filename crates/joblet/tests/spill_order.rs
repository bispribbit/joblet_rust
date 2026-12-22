// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_tree_spill_order.cpp`.
//!
//! A spill list hands its joblets back oldest first within a priority. The interface does not promise that, but without
//! it a steady backlog would bury the oldest joblets. The order does not show directly, because each removal hands its
//! entry to a spilled joblet, only through the entries that the spilled joblets get. The first test also relies on the
//! order in which a descent scans the entries.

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
    Joblets, TestContext, TestSettings, TestTree, add, add_range, assert_empty, assert_full, drain,
    drain_and_count, num_accounted_entries, variant_tests,
};
use joblet::Priority;

variant_tests! {
    drains_a_spill_list_in_order_single_threaded,
    returns_every_spilled_joblet_under_a_steady_backlog,
}

const NUM_SPILLED: u32 = 512;

/// Adds every joblet at one priority, so that the last [`NUM_SPILLED`] spill in the order of their adds: there is
/// nothing less important to evict.
fn overfill<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
) {
    add_range(tree, context, joblets, 0..joblets.len(), Priority::Normal);

    assert_eq!(joblets.len(), tree.capacity() + NUM_SPILLED);
    assert_full(tree, NUM_SPILLED);
}

fn drains_a_spill_list_in_order_single_threaded<S: TestSettings>() {
    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_resident + NUM_SPILLED);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // The first context of a tree starts at lane 0, so entry N gets joblet N.
    overfill(&tree, &mut context, &joblets);

    // A removal moves its scan past the entry before a spilled joblet gets it. The first 512 removals so seat the
    // spilled joblets in the entries 0 to 511, behind the scan. The other removals drain the entries from 512 on, wrap
    // around to entry 0, and return the 512 joblets in the order of the list.
    let removed = drain(&tree, &mut context, &joblets);
    assert_eq!(removed.len(), joblets.len() as usize);

    let (residents, spilled) = removed.split_at(num_resident as usize);
    assert!(
        residents.iter().copied().eq(0..num_resident),
        "the resident joblets come back in the order of their entries"
    );
    // A stack would return them in the reverse order.
    assert!(
        spilled.iter().copied().eq(num_resident..joblets.len()),
        "the spilled joblets come back oldest first"
    );

    assert_empty(&tree, [&mut context]);
}

fn returns_every_spilled_joblet_under_a_steady_backlog<S: TestSettings>() {
    let joblets = Joblets::new(TestTree::<S>::NUM_JOBLETS_PER_SUBTREE + NUM_SPILLED);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    overfill(&tree, &mut context, &joblets);

    // The backlog stays the same: every pass seats one spilled joblet and spills the one that it removed. Four rounds
    // over all joblets are enough for a list to reach every one. A stack would only ever reach the residents and one
    // spilled joblet.
    let num_passes = 4 * joblets.len();

    let mut seen: Vec<_> = (0..num_passes)
        .map_while(|_| {
            // One thread alone never misses while there is work. The check of the count reports it if it does.
            let joblet = tree.try_remove(&mut context)?;
            add(&tree, &mut context, joblet, Priority::Normal.into());
            Some(joblets.index_of(joblet))
        })
        .collect();
    assert_eq!(seen.len(), num_passes as usize, "a removal missed");

    // Every joblet has to run at least once.
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), joblets.len() as usize, "distinct joblets");

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, joblets.len());
    assert_eq!(stats.num_spilled_joblets, NUM_SPILLED);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    let num_removed = drain_and_count(&tree, &mut context);
    assert_eq!(num_removed, joblets.len());
}
