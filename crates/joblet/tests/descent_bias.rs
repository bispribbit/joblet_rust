//! Port of `tests/sources/test_joblet_tree_descent_bias.cpp`.
//!
//! Every test case is ported.
//!
//! A removal starts to scan where the last one of its context stopped. The first context of a tree starts at entry 0,
//! and an add takes the first free entry, so in a new tree joblet `i` is in entry `i`.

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

extern crate alloc;

use alloc::collections::VecDeque;

use common::{Joblets, TestContext, TestSettings, TestTree, add, variant_tests};
use joblet::Priority;

variant_tests! {
    drains_in_one_pass,
    rotates_within_a_leaf,
    does_not_starve_a_high_leaf,
    reaches_every_leaf_of_a_static_population,
    reaches_every_leaf_of_a_static_population_with_two_contexts,
}

fn add_all<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
) {
    for index in 0..joblets.len() {
        add(tree, context, joblets.get(index), Priority::Normal.into());
    }
}

/// Removes joblets until the first miss and returns their indices, in the order of the removals.
fn drain<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
) -> Vec<u32> {
    core::iter::from_fn(|| tree.try_remove(context))
        .map(|joblet| joblets.index_of(joblet))
        .collect()
}

fn drains_in_one_pass<S: TestSettings>() {
    // Two full leaves: the scan has to cross from one to the other, and wrap to what it skipped.
    const NUM_JOBLETS: u32 = 128;

    let joblets = Joblets::new(NUM_JOBLETS);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    add_all(&tree, &mut context, &joblets);

    let mut removed = drain(&tree, &mut context, &joblets);
    removed.sort_unstable();

    assert!(removed.into_iter().eq(0..NUM_JOBLETS));
    assert_eq!(tree.stats().num_total_joblets, 0);
}

fn rotates_within_a_leaf<S: TestSettings>() {
    const NUM_JOBLETS: u32 = 64;

    let joblets = Joblets::new(NUM_JOBLETS);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    add_all(&tree, &mut context, &joblets);

    let removed = drain(&tree, &mut context, &joblets);
    assert_eq!(removed.len(), NUM_JOBLETS as usize);

    // Two checks, to tell a new first lane from a scan that skips or repeats an entry.
    let first = removed[0];
    assert_eq!(first, 0);
    assert!(
        removed
            .into_iter()
            .eq((0..NUM_JOBLETS).map(|index| (first + index) % NUM_JOBLETS))
    );
}

fn does_not_starve_a_high_leaf<S: TestSettings>() {
    // One joblet in the second leaf. A scan from bit 0 would only ever find the joblets that go back to the first.
    const NUM_JOBLETS: u32 = 65;

    let joblets = Joblets::new(NUM_JOBLETS);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    add_all(&tree, &mut context, &joblets);

    let mut num_times_removed = [0; NUM_JOBLETS as usize];

    for _ in 0..NUM_JOBLETS * 2 {
        let joblet = tree.try_remove(&mut context).unwrap();
        num_times_removed[joblets.index_of(joblet) as usize] += 1;

        add(&tree, &mut context, joblet, Priority::Normal.into());
    }

    assert!(!num_times_removed.contains(&0), "{num_times_removed:?}");

    drain(&tree, &mut context, &joblets);
    assert_eq!(tree.stats().num_total_joblets, 0);
}

/// Removes and adds joblets in turn, in a subtree whose population does not change, and returns how many joblets no
/// owner removed in the second half of the run.
///
/// A thief takes `num_captured` joblets out first, which leaves a leaf short. A bias that moves on after a fixed number
/// of removals then falls into step with the end of that leaf, for about half of the counts, and skips the same part
/// of a full leaf on every lap. The walk is deterministic, so one thread is enough to see it.
fn count_never_removed<S: TestSettings>(
    num_joblets: u32,
    num_owners: u32,
    num_captured: u32,
    num_inflight: u32,
) -> usize {
    /// An index past the last subtree means the same subtree with another first lane: the second owner starts in the
    /// middle of another leaf.
    const OWNER_LANE_STRIDE: u32 = 7;

    // The walk repeats itself once it has settled, which takes two owners less than half of the laps.
    let num_removals_per_owner = 8 * num_joblets;

    let joblets = Joblets::new(num_joblets);
    let tree = TestTree::<S>::new(1).unwrap();

    let mut owners: Vec<_> = (0..num_owners)
        .map(|owner_index| TestContext::with_subtree(&tree, owner_index * OWNER_LANE_STRIDE))
        .collect();
    let mut thief = TestContext::with_subtree(&tree, 0);

    add_all(&tree, &mut owners[0], &joblets);

    let captured: Vec<_> = (0..num_captured)
        .map(|_| tree.try_remove(&mut thief).unwrap())
        .collect();

    // The owners add to the entries that this frees.
    thief.flush();

    let mut inflight: Vec<VecDeque<_>> = owners
        .iter_mut()
        .map(|owner| {
            (0..num_inflight)
                .map(|_| tree.try_remove(owner).unwrap())
                .collect()
        })
        .collect();

    let mut is_removed = vec![false; num_joblets as usize];

    for &joblet in &captured {
        is_removed[joblets.index_of(joblet) as usize] = true;
    }

    for removal_index in 0..num_removals_per_owner {
        for (owner, inflight) in owners.iter_mut().zip(&mut inflight) {
            let oldest = inflight.pop_front().unwrap();
            add(&tree, owner, oldest, Priority::Normal.into());

            let joblet = tree.try_remove(owner).unwrap();
            inflight.push_back(joblet);

            if removal_index >= num_removals_per_owner / 2 {
                is_removed[joblets.index_of(joblet) as usize] = true;
            }
        }
    }

    for joblet in captured.into_iter().chain(inflight.into_iter().flatten()) {
        add(&tree, &mut thief, joblet, Priority::Normal.into());
    }

    drain(&tree, &mut owners[0], &joblets);
    assert_eq!(tree.stats().num_total_joblets, 0);

    is_removed
        .into_iter()
        .filter(|is_removed| !is_removed)
        .count()
}

fn check_static_population<S: TestSettings>(num_joblets: u32, num_owners: u32) {
    const MAX_NUM_CAPTURED: u32 = 128;

    let failures: Vec<_> = [1, 4]
        .into_iter()
        .flat_map(|num_inflight| {
            (0..MAX_NUM_CAPTURED).map(move |num_captured| (num_captured, num_inflight))
        })
        .filter(|&(num_captured, num_inflight)| {
            count_never_removed::<S>(num_joblets, num_owners, num_captured, num_inflight) != 0
        })
        .collect();

    assert!(
        failures.is_empty(),
        "joblets never removed with these (captured, in flight) counts: {failures:?}"
    );
}

// The C++ library measured these populations, and the lane stride, against a bias that counts removals: 126 of the 256
// configurations starved a joblet in both tests. Measure again before changing them.

fn reaches_every_leaf_of_a_static_population<S: TestSettings>() {
    check_static_population::<S>(8 * S::NUM_JOBLETS_PER_LEAF_NODE, 1);
}

fn reaches_every_leaf_of_a_static_population_with_two_contexts<S: TestSettings>() {
    check_static_population::<S>(16 * S::NUM_JOBLETS_PER_LEAF_NODE, 2);
}
