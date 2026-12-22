// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_tree_num_priorities.cpp`.
//!
//! Numbers of priorities other than the 4 of the common tests. Every variant of the settings goes through all of them.
//!
//! Not ported:
//! * the static assertions that `boost_n` is constrained out of trees of one and two priorities: such a call fails to
//!   compile in Rust as well, which an integration test cannot check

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

use core::ptr::NonNull;

use common::{
    Joblets, TestSettings, add, add_batch, assert_each_removed_once, assert_empty, drain,
    num_accounted_entries,
};
use joblet::{BoostContext, Joblet, MAX_PRIORITIES, ThreadContext, Tree};

/// Runs `fn name<const N: usize, S: TestSettings>()` for a number of priorities, once per variant of the settings.
macro_rules! priority_count_tests {
    ($($module:ident: $num_priorities:expr => [$($name:ident),* $(,)?];)*) => {
        $(
            mod $module {
                $(
                    fn $name<S: crate::common::TestSettings>() {
                        super::$name::<{ $num_priorities }, S>();
                    }
                )*

                crate::common::variant_tests! { $($name),* }
            }
        )*
    };
}

// One and two priorities leave nothing to boost, three is the smallest count that does, and five and more go past the
// named priorities of `joblet::Priority`.
priority_count_tests! {
    one_priority: 1 => [
        removes_in_strict_priority_order,
        returns_every_joblet_that_spilled,
        reports_what_it_contains_below_each_priority,
        adds_a_batch_at_its_first_and_its_last_priority,
    ];
    two_priorities: 2 => [
        removes_in_strict_priority_order,
        returns_every_joblet_that_spilled,
        reports_what_it_contains_below_each_priority,
        adds_a_batch_at_its_first_and_its_last_priority,
    ];
    three_priorities: 3 => [
        removes_in_strict_priority_order,
        returns_every_joblet_that_spilled,
        reports_what_it_contains_below_each_priority,
        boosts_one_priority_a_call_and_never_into_priority_0,
        adds_a_batch_at_its_first_and_its_last_priority,
    ];
    five_priorities: 5 => [
        removes_in_strict_priority_order,
        returns_every_joblet_that_spilled,
        reports_what_it_contains_below_each_priority,
        boosts_one_priority_a_call_and_never_into_priority_0,
        adds_a_batch_at_its_first_and_its_last_priority,
    ];
    eight_priorities: 8 => [
        removes_in_strict_priority_order,
        returns_every_joblet_that_spilled,
        reports_what_it_contains_below_each_priority,
        boosts_one_priority_a_call_and_never_into_priority_0,
        adds_a_batch_at_its_first_and_its_last_priority,
    ];
    max_priorities: joblet::MAX_PRIORITIES => [
        removes_in_strict_priority_order,
        returns_every_joblet_that_spilled,
        reports_what_it_contains_below_each_priority,
        boosts_one_priority_a_call_and_never_into_priority_0,
        adds_a_batch_at_its_first_and_its_last_priority,
    ];
}

const _: () = assert!(MAX_PRIORITIES > 8, "the counts above are all different");

fn removes_in_strict_priority_order<const N: usize, S: TestSettings>() {
    const NUM_JOBLETS_PER_PRIORITY: u32 = 100;

    let num_joblets = NUM_JOBLETS_PER_PRIORITY * N as u32;

    let joblets = Joblets::new(num_joblets);
    let tree = Tree::<N, S>::new(1).unwrap();
    let mut context = ThreadContext::new(&tree);

    assert_eq!(tree.capacity(), Tree::<N, S>::NUM_JOBLETS_PER_SUBTREE);

    // One contiguous block per priority, so that the index of a joblet tells its priority. The least important block
    // first, so that the order of the adds is not the expected one: a removal in FIFO order, or by locality, would
    // show.
    for priority in (0..N as u32).rev() {
        for index in 0..NUM_JOBLETS_PER_PRIORITY {
            let joblet = joblets.get(priority * NUM_JOBLETS_PER_PRIORITY + index);
            add(&tree, &mut context, joblet, priority);
        }
    }

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, num_joblets);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_joblets, [NUM_JOBLETS_PER_PRIORITY; N]);

    let indices = drain(&tree, &mut context, &joblets);
    assert!(
        indices.is_sorted_by_key(|index| index / NUM_JOBLETS_PER_PRIORITY),
        "a joblet came out after a less important one"
    );
    assert_each_removed_once(indices, 0..joblets.len());

    assert_empty(&tree, [&mut context]);
}

fn returns_every_joblet_that_spilled<const N: usize, S: TestSettings>() {
    // The first half fills the subtree with every priority. The second half, all at priority 0, finds it full and
    // evicts less important joblets into the spill lists. With one priority there are none, and the new joblets spill
    // themselves.
    let num_resident = Tree::<N, S>::NUM_JOBLETS_PER_SUBTREE;
    let num_joblets = num_resident * 2;

    let joblets = Joblets::new(num_joblets);
    let tree = Tree::<N, S>::new(1).unwrap();
    let mut context = ThreadContext::new(&tree);

    let mut num_added = [0; N];

    for index in 0..num_joblets {
        let priority = if index < num_resident {
            index % N as u32
        } else {
            0
        };

        add(&tree, &mut context, joblets.get(index), priority);
        num_added[priority as usize] += 1;
    }

    context.flush();
    let stats = tree.stats();

    assert_eq!(stats.num_total_joblets, num_joblets);
    assert_eq!(stats.num_spilled_joblets, num_joblets - num_resident);
    assert_eq!(num_accounted_entries(&stats), num_resident);
    // The counts per priority include the resident and the spilled joblets.
    assert_eq!(stats.num_joblets, num_added);

    // Every joblet comes back once. Spill lists promise no order.
    let indices = drain(&tree, &mut context, &joblets);
    assert_each_removed_once(indices, 0..joblets.len());

    assert_empty(&tree, [&mut context]);
}

fn reports_what_it_contains_below_each_priority<const N: usize, S: TestSettings>() {
    let joblet = Joblet::new();

    // One joblet at each priority. A new tree each time: a deferred clear would leave a stale bit in the root behind.
    for added_priority in 0..N as u32 {
        let tree = Tree::<N, S>::new(1).unwrap();
        let mut context = ThreadContext::new(&tree);

        for priority in 0..N as u32 {
            assert!(!tree.contains_below(priority));
        }

        add(&tree, &mut context, NonNull::from(&joblet), added_priority);

        for priority in 0..N as u32 {
            assert_eq!(
                tree.contains_below(priority),
                added_priority < priority,
                "joblet at {added_priority}, below {priority}"
            );
        }

        assert_eq!(tree.try_remove(&mut context), Some(NonNull::from(&joblet)));
    }
}

fn boosts_one_priority_a_call_and_never_into_priority_0<const N: usize, S: TestSettings>() {
    let joblets = Joblets::new(2);
    let [blocker, boosted] = [joblets.get(0), joblets.get(1)];

    let tree = Tree::<N, S>::new(1).unwrap();
    let mut context = ThreadContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    // Each priority below 0 climbs by one level per call, and stops at priority 1.
    for start_priority in 1..N as u32 {
        // More important work, without which nothing below it starves.
        add(&tree, &mut context, blocker, 0);
        add(&tree, &mut context, boosted, start_priority);

        let mut expected_priority = start_priority;

        // More calls than it takes to reach priority 1, where the joblet has to stay.
        for _ in 0..=N {
            // A boost raises priority 2 and the less important ones. It never promotes priority 1 to priority 0.
            let can_be_raised = expected_priority >= 2;

            assert_eq!(
                tree.boost_n(&mut boost_context, 8),
                u32::from(can_be_raised)
            );
            expected_priority -= u32::from(can_be_raised);

            let mut expected_counts = [0; N];
            expected_counts[0] = 1;
            expected_counts[expected_priority as usize] = 1;
            assert_eq!(tree.stats().num_joblets, expected_counts);
        }

        // The blocker at priority 0 still leaves before the boosted joblet.
        assert_eq!(tree.try_remove(&mut context), Some(blocker));
        assert_eq!(tree.try_remove(&mut context), Some(boosted));
        assert_eq!(tree.try_remove(&mut context), None);
    }

    // An empty tree has nothing to boost.
    assert_eq!(tree.boost_n(&mut boost_context, 8), 0);
}

fn adds_a_batch_at_its_first_and_its_last_priority<const N: usize, S: TestSettings>() {
    // More than the 64 entries of a leaf, so that each batch spans two leaves.
    const NUM_JOBLETS_PER_BATCH: u32 = 70;

    let joblets = Joblets::new(NUM_JOBLETS_PER_BATCH * 2);
    let tree = Tree::<N, S>::new(1).unwrap();
    let mut context = ThreadContext::new(&tree);

    let batch = joblets.pointers(0..joblets.len());
    let (first_batch, last_batch) = batch.split_at(NUM_JOBLETS_PER_BATCH as usize);

    // The least important batch first, so that the removals have to turn the order around.
    let last_priority = N - 1;
    add_batch(&tree, &mut context, last_batch, last_priority as u32);
    add_batch(&tree, &mut context, first_batch, 0);

    // With one priority, both batches are at priority 0.
    let mut expected_counts = [0; N];
    expected_counts[0] += NUM_JOBLETS_PER_BATCH;
    expected_counts[last_priority] += NUM_JOBLETS_PER_BATCH;

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, NUM_JOBLETS_PER_BATCH * 2);
    assert_eq!(stats.num_joblets, expected_counts);

    // All of priority 0 leaves before the least important priority, if there are both.
    let indices = drain(&tree, &mut context, &joblets);
    assert!(
        N == 1 || indices.is_sorted_by_key(|index| index / NUM_JOBLETS_PER_BATCH),
        "the batches came out in the wrong order"
    );
    assert_each_removed_once(indices, 0..joblets.len());

    assert_empty(&tree, [&mut context]);
}
