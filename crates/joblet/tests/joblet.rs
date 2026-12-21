//! Port of `tests/sources/test_joblet.cpp`.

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
    Joblets, TestContext, TestSettings, TestTree, add, flushed_stats, num_accounted_entries,
    variant_tests,
};
use joblet::Priority;

variant_tests! {
    spilled_joblet_comes_back_once_and_is_reusable,
}

fn spilled_joblet_comes_back_once_and_is_reusable<S: TestSettings>() {
    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_resident + 1);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // One priority, so the joblet that finds the tree full cannot displace another one.
    for index in 0..=num_resident {
        add(
            &tree,
            &mut context,
            joblets.get(index),
            Priority::Normal.into(),
        );
    }

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, num_resident + 1);
    assert_eq!(stats.num_spilled_joblets, 1);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    let spilled_joblet = joblets.get(num_resident);
    let mut num_removed = 0;
    let mut num_spilled_joblet_removed = 0;

    while let Some(joblet) = tree.try_remove(&mut context) {
        num_spilled_joblet_removed += u32::from(joblet == spilled_joblet);
        num_removed += 1;
    }

    assert_eq!(num_spilled_joblet_removed, 1);
    assert_eq!(num_removed, num_resident + 1);

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    // The state word held a link: the removal has to reset it, or a debug build rejects this add.
    add(&tree, &mut context, spilled_joblet, Priority::High.into());

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 1);
    assert_eq!(stats.num_joblets[Priority::High as usize], 1);
    assert_eq!(tree.try_remove(&mut context), Some(spilled_joblet));
}
