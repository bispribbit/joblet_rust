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

use common::{Joblets, TestContext, TestSettings, TestTree, add, variant_tests};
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
    const NUM_JOBLETS: u32 = 64;

    // The consumer owns the subtree with the low priority work and steals first, or the one with the realtime work.
    // Contexts bind round robin, so the order of their creation decides.
    for owns_realtime_subtree in [false, true] {
        let joblets = Joblets::new(NUM_JOBLETS * 2);
        let tree = TestTree::<S>::new(2).unwrap();

        let early_context = owns_realtime_subtree.then(|| TestContext::new(&tree));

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

        drain_in_order(&tree, &mut main_context, &joblets, NUM_JOBLETS, |index| {
            index >= NUM_JOBLETS
        });

        assert_eq!(tree.stats().num_total_joblets, 0);
    }
}

fn ordering_with_work_spread_over_many_subtrees<S: TestSettings>() {
    const NUM_SUBTREES: u32 = 5;
    const NUM_REALTIME_SUBTREES: u32 = 4;
    const NUM_LOW_JOBLETS: u32 = 128;
    const NUM_REALTIME_JOBLETS: u32 = NUM_REALTIME_SUBTREES * 128;

    let joblets = Joblets::new(NUM_LOW_JOBLETS + NUM_REALTIME_JOBLETS);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();

    let mut contexts: Vec<_> = (0..NUM_SUBTREES).map(|_| TestContext::new(&tree)).collect();

    // The consumer owns subtree 0, which holds only low priority work: a drain of the local work first would show.
    for index in 0..NUM_LOW_JOBLETS {
        add(
            &tree,
            &mut contexts[0],
            joblets.get(index),
            Priority::Low.into(),
        );
    }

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

    drain_in_order(
        &tree,
        &mut contexts[0],
        &joblets,
        NUM_REALTIME_JOBLETS,
        |index| index >= NUM_LOW_JOBLETS,
    );

    for context in &mut contexts {
        context.flush();
    }

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}
