//! Port of `tests/sources/test_joblet_tree_spill_order.cpp`.
//!
//! A spill list hands its joblets back oldest first. The interface does not promise that, but without it a steady
//! backlog would bury the oldest joblets. The order only shows through the entries that the spilled joblets get.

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
    drains_a_spill_list_in_order_single_threaded,
    returns_every_spilled_joblet_under_a_steady_backlog,
}

const NUM_SPILLED: u32 = 512;

/// Adds every joblet at one priority, so that the last [`NUM_SPILLED`] spill in the order of their adds.
fn overfill<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
) {
    for index in 0..joblets.len() {
        add(tree, context, joblets.get(index), Priority::Normal.into());
    }

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, joblets.len());
    assert_eq!(stats.num_spilled_joblets, NUM_SPILLED);
    assert_eq!(stats.num_free_entries, 0);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());
}

fn drains_a_spill_list_in_order_single_threaded<S: TestSettings>() {
    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_resident + NUM_SPILLED);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // The first context of a tree starts at lane 0, so entry N gets joblet N.
    overfill(&tree, &mut context, &joblets);

    // A removal moves its scan past the entry before a spilled joblet gets it. The first 512 removals so seat the
    // spilled joblets behind the scan, which reaches them after the last resident one, in the order of the list.
    let removed: Vec<_> = core::iter::from_fn(|| tree.try_remove(&mut context))
        .map(|joblet| joblets.index_of(joblet))
        .collect();
    assert_eq!(removed.len(), joblets.len() as usize);

    let (residents, spilled) = removed.split_at(num_resident as usize);
    assert!(
        residents.iter().copied().eq(0..num_resident),
        "the resident joblets come back in the order of their entries"
    );
    assert!(
        spilled.iter().copied().eq(num_resident..joblets.len()),
        "the spilled joblets come back oldest first"
    );

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

fn returns_every_spilled_joblet_under_a_steady_backlog<S: TestSettings>() {
    let joblets = Joblets::new(TestTree::<S>::NUM_JOBLETS_PER_SUBTREE + NUM_SPILLED);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    overfill(&tree, &mut context, &joblets);

    // Every pass seats one spilled joblet and spills the one that it removed. A stack would only ever reach the
    // residents and one spilled joblet.
    let num_passes = 4 * joblets.len();

    let mut seen: Vec<_> = (0..num_passes)
        .map_while(|_| {
            let joblet = tree.try_remove(&mut context)?;
            add(&tree, &mut context, joblet, Priority::Normal.into());
            Some(joblets.index_of(joblet))
        })
        .collect();
    assert_eq!(seen.len(), num_passes as usize, "a removal missed");

    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), joblets.len() as usize, "distinct joblets");

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, joblets.len());
    assert_eq!(stats.num_spilled_joblets, NUM_SPILLED);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    let num_removed = core::iter::from_fn(|| tree.try_remove(&mut context)).count();
    assert_eq!(num_removed, joblets.len() as usize);
}
