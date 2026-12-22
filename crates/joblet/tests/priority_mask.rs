// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_tree_priority_mask.cpp`.
//!
//! Masked removals from the subtree of the caller, from other ones and from the spill lists. They have to respect both
//! masks, keep the priority order, and lose nothing while other threads work on the tree.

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

use core::ops::Range;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};
use core::time::Duration;
use std::time::Instant;

use common::{
    Defaults, Joblets, NUM_PRIORITIES, Random, TestContext, TestSettings, TestTree, add,
    assert_empty, panics, variant_tests, wait_for_all,
};
use joblet::{Joblet, Priority};

variant_tests! {
    priority_mask_takes_only_the_priorities_it_holds_in_order,
    priority_mask_takes_work_from_another_subtree_in_the_strict_order,
    priority_mask_reaches_another_subtree_after_its_own_subtree_empties,
    priority_mask_takes_spilled_joblets_of_its_priorities_only,
    steal_mask_takes_work_only_from_the_subtrees_it_holds,
    steal_mask_holds_a_call_back_while_the_work_outside_it_is_all_there_is,
    steal_mask_takes_spilled_joblets_only_from_the_subtrees_it_holds,
    contains_and_contains_below_report_resident_and_spilled_work,
    try_remove_final_clears_local_stale_bits_and_reaches_remote_work,
    priority_masks_lose_no_joblet_against_concurrent_removals,
    steal_masks_lose_no_joblet_against_concurrent_removals,
    priority_and_steal_masks_lose_no_joblet_against_concurrent_removals,
}

const REALTIME: u32 = Priority::Realtime as u32;
const HIGH: u32 = Priority::High as u32;
const NORMAL: u32 = Priority::Normal as u32;
const LOW: u32 = Priority::Low as u32;

const FOREGROUND: u32 = 1 << REALTIME | 1 << HIGH;
const BACKGROUND: u32 = 1 << NORMAL | 1 << LOW;

const ALL_PRIORITIES: u32 = TestTree::<Defaults>::ALL_PRIORITIES_MASK;
const ALL_SUBTREES: u64 = TestTree::<Defaults>::ALL_SUBTREES_MASK;

const _: () = assert!(ALL_PRIORITIES == 0xF && ALL_SUBTREES == u64::MAX);

/// Joblets that remember the priority they were last added at.
struct Jobs {
    joblets: Joblets,
    priorities: Box<[AtomicU32]>,
}

impl Jobs {
    fn new(num_jobs: u32) -> Self {
        Self {
            joblets: Joblets::new(num_jobs),
            priorities: (0..num_jobs).map(|_| AtomicU32::new(0)).collect(),
        }
    }

    fn priority_of(&self, index: u32) -> u32 {
        self.priorities[index as usize].load(Relaxed)
    }

    fn add<S: TestSettings>(
        &self,
        tree: &TestTree<S>,
        context: &mut TestContext<'_, S>,
        indices: Range<u32>,
        priority: u32,
    ) {
        for index in indices {
            self.priorities[index as usize].store(priority, Relaxed);
            add(tree, context, self.joblets.get(index), priority);
        }
    }

    /// Removes joblets with these masks until there are none, checks each one against the priority mask, and returns
    /// their priorities.
    fn drain<S: TestSettings>(
        &self,
        tree: &TestTree<S>,
        context: &mut TestContext<'_, S>,
        priority_mask: u32,
        steal_mask: u64,
    ) -> Vec<u32> {
        core::iter::from_fn(|| tree.try_remove_masked(context, priority_mask, steal_mask))
            .map(|joblet| {
                let priority = self.priority_of(self.joblets.index_of(joblet));
                assert!(
                    priority_mask >> priority & 1 != 0,
                    "mask {priority_mask:#b} took priority {priority}"
                );
                priority
            })
            .collect()
    }
}

/// Returns `num_jobs` times each of these priorities, in this order: what a drain in strict order returns.
fn in_order(num_jobs: u32, priorities: &[u32]) -> Vec<u32> {
    priorities
        .iter()
        .flat_map(|&priority| core::iter::repeat_n(priority, num_jobs as usize))
        .collect()
}

fn priority_mask_takes_only_the_priorities_it_holds_in_order<S: TestSettings>() {
    const NUM: u32 = 100;

    let jobs = Jobs::new(NUM * NUM_PRIORITIES as u32);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // The least important first, so that the order of the adds is not the expected one.
    for priority in (0..NUM_PRIORITIES as u32).rev() {
        let indices = priority * NUM..(priority + 1) * NUM;
        jobs.add(&tree, &mut context, indices, priority);
    }

    // An empty mask, and one that only holds a priority that the tree does not have, find nothing although there is
    // work.
    for mask in [0, 1 << NUM_PRIORITIES] {
        assert_eq!(
            tree.try_remove_masked(&mut context, mask, ALL_SUBTREES),
            None
        );
    }

    assert_eq!(
        jobs.drain(&tree, &mut context, 1 << LOW, ALL_SUBTREES),
        in_order(NUM, &[LOW])
    );
    assert_eq!(
        jobs.drain(&tree, &mut context, 1 << HIGH | 1 << NORMAL, ALL_SUBTREES),
        in_order(NUM, &[HIGH, NORMAL])
    );
    // `u32::MAX` holds every priority. Only realtime work is left by now.
    assert_eq!(
        jobs.drain(&tree, &mut context, u32::MAX, ALL_SUBTREES),
        in_order(NUM, &[REALTIME])
    );
    assert_eq!(tree.try_remove(&mut context), None);

    assert_empty(&tree, [&mut context]);
}

fn priority_mask_takes_work_from_another_subtree_in_the_strict_order<S: TestSettings>() {
    const NUM: u32 = 50;

    let jobs = Jobs::new(NUM * 3);
    let tree = TestTree::<S>::new(2).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    let mut other_context = TestContext::with_subtree(&tree, 1);

    // The high work of the other subtree goes before the low work at home, and its normal work stays.
    jobs.add(&tree, &mut context, 0..NUM, LOW);
    jobs.add(&tree, &mut other_context, NUM..NUM * 2, HIGH);
    jobs.add(&tree, &mut other_context, NUM * 2..NUM * 3, NORMAL);

    assert_eq!(
        tree.try_remove_masked(&mut context, 1 << REALTIME, ALL_SUBTREES),
        None
    );
    assert_eq!(
        jobs.drain(&tree, &mut context, 1 << HIGH | 1 << LOW, ALL_SUBTREES),
        in_order(NUM, &[HIGH, LOW])
    );
    assert_eq!(
        jobs.drain(&tree, &mut context, 1 << NORMAL, ALL_SUBTREES),
        in_order(NUM, &[NORMAL])
    );

    assert_empty(&tree, [&mut context, &mut other_context]);
}

fn priority_mask_reaches_another_subtree_after_its_own_subtree_empties<S: TestSettings>() {
    const NUM: u32 = 50;

    let jobs = Jobs::new(NUM * 2);
    let tree = TestTree::<S>::new(2).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    let mut other_context = TestContext::with_subtree(&tree, 1);

    // High work at home, and low work in the other subtree.
    jobs.add(&tree, &mut context, 0..NUM, HIGH);
    jobs.add(&tree, &mut other_context, NUM..NUM * 2, LOW);

    let mut remove = || {
        tree.try_remove_masked(&mut context, ALL_PRIORITIES, ALL_SUBTREES)
            .map(|joblet| jobs.priority_of(jobs.joblets.index_of(joblet)))
    };

    for _ in 0..NUM {
        assert_eq!(remove(), Some(HIGH));
    }

    // The deferred clear of the last leaf leaves a stale bit at the high priority. One call misses on it and clears it,
    // and the next one steals. Work that is left allows no second miss in a row.
    let mut num_misses = 0;

    for _ in 0..NUM {
        let priority = remove().or_else(|| {
            num_misses += 1;
            remove()
        });
        assert_eq!(priority, Some(LOW), "after {num_misses} misses");
    }

    // Without deferred clears there is no stale bit, and so no miss.
    assert_eq!(num_misses, u32::from(S::DEFER_CACHED_LEAF_CLEAR));
    assert_eq!(remove(), None);

    assert_empty(&tree, [&mut context, &mut other_context]);
}

fn priority_mask_takes_spilled_joblets_of_its_priorities_only<S: TestSettings>() {
    const NUM_SPILLED: u32 = 16;

    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let jobs = Jobs::new(num_resident + NUM_SPILLED);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // More important work fills the tree, so that all the low work spills.
    let spilled = num_resident..num_resident + NUM_SPILLED;
    jobs.add(&tree, &mut context, 0..num_resident, HIGH);
    jobs.add(&tree, &mut context, spilled.clone(), LOW);
    assert_eq!(tree.stats().num_spilled_joblets, NUM_SPILLED);

    // There is no normal work, neither in an entry nor on a spill list.
    assert_eq!(
        tree.try_remove_masked(&mut context, 1 << NORMAL, ALL_SUBTREES),
        None
    );

    // Spill lists are first in, first out here: a masked drain returns the joblets in the order of their adds.
    for index in spilled {
        assert_eq!(
            tree.try_remove_masked(&mut context, 1 << LOW, ALL_SUBTREES),
            Some(jobs.joblets.get(index))
        );
    }

    assert_eq!(
        tree.try_remove_masked(&mut context, 1 << LOW, ALL_SUBTREES),
        None
    );
    assert_eq!(tree.stats().num_spilled_joblets, 0);
    assert_eq!(
        jobs.drain(&tree, &mut context, 1 << HIGH, ALL_SUBTREES),
        in_order(num_resident, &[HIGH])
    );

    assert_empty(&tree, [&mut context]);
}

fn steal_mask_takes_work_only_from_the_subtrees_it_holds<S: TestSettings>() {
    const NUM: u32 = 50;

    let jobs = Jobs::new(NUM * 4);
    let tree = TestTree::<S>::new(4).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    let mut high_context = TestContext::with_subtree(&tree, 1);
    let mut normal_context = TestContext::with_subtree(&tree, 2);
    let mut realtime_context = TestContext::with_subtree(&tree, 3);

    // Subtree 0 starts empty, and each of the others has work of one priority. The steal mask limits the subtrees that
    // a call may take from, and the strict priority order holds between those.
    let low_jobs = 0..NUM;
    jobs.add(&tree, &mut high_context, NUM..NUM * 2, HIGH);
    jobs.add(&tree, &mut normal_context, NUM * 2..NUM * 3, NORMAL);
    jobs.add(&tree, &mut realtime_context, NUM * 3..NUM * 4, REALTIME);

    for (priority_mask, steal_mask) in [
        // No subtree, or only the empty one at home.
        (ALL_PRIORITIES, 0),
        (ALL_PRIORITIES, 1 << 0),
        // Subtree 3 holds realtime work only.
        (1 << HIGH, 1 << 3),
        // Subtrees that the tree does not have.
        (1 << HIGH, u64::MAX << 4),
    ] {
        assert_eq!(
            tree.try_remove_masked(&mut context, priority_mask, steal_mask),
            None,
            "priorities {priority_mask:#b}, subtrees {steal_mask:#b}"
        );
    }

    // The normal work of subtree 2 goes before the low work at home.
    jobs.add(&tree, &mut context, low_jobs.clone(), LOW);
    assert_eq!(
        jobs.drain(&tree, &mut context, 1 << NORMAL | 1 << LOW, 1 << 2),
        in_order(NUM, &[NORMAL, LOW])
    );

    // A steal mask can hold work back, but never lets less important work go first: the realtime work of subtree 3 is
    // outside the mask, and comes out before the work of subtrees 0 and 1 that the call may take.
    jobs.add(&tree, &mut context, low_jobs, LOW);
    assert_eq!(
        jobs.drain(&tree, &mut context, ALL_PRIORITIES, 1 << 1),
        in_order(NUM, &[REALTIME, HIGH, LOW])
    );

    assert_empty(
        &tree,
        [
            &mut context,
            &mut high_context,
            &mut normal_context,
            &mut realtime_context,
        ],
    );
}

fn steal_mask_holds_a_call_back_while_the_work_outside_it_is_all_there_is<S: TestSettings>() {
    let jobs = Jobs::new(2);
    let tree = TestTree::<S>::new(2).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    let mut other_context = TestContext::with_subtree(&tree, 1);

    jobs.add(&tree, &mut other_context, 0..1, REALTIME);

    // The only work is outside the mask.
    for _ in 0..4 {
        assert_eq!(
            tree.try_remove_masked(&mut context, ALL_PRIORITIES, 0),
            None
        );
    }

    // Low work at home, which must not overtake the realtime work: the call takes that one after all.
    jobs.add(&tree, &mut context, 1..2, LOW);

    for index in 0..2 {
        assert_eq!(
            tree.try_remove_masked(&mut context, ALL_PRIORITIES, 0),
            Some(jobs.joblets.get(index))
        );
    }

    assert_empty(&tree, [&mut context, &mut other_context]);
}

fn steal_mask_takes_spilled_joblets_only_from_the_subtrees_it_holds<S: TestSettings>() {
    const NUM_SPILLED: u32 = 16;

    let num_resident = 2 * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let jobs = Jobs::new(num_resident + NUM_SPILLED);
    let tree = TestTree::<S>::new(2).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    let mut other_context = TestContext::with_subtree(&tree, 1);

    // Subtree 1 fills both subtrees, so that its low work ends on its own spill list.
    let spilled = num_resident..num_resident + NUM_SPILLED;
    jobs.add(&tree, &mut other_context, 0..num_resident, HIGH);
    jobs.add(&tree, &mut other_context, spilled.clone(), LOW);
    assert_eq!(tree.stats().num_spilled_joblets, NUM_SPILLED);

    for steal_mask in [0, 1 << 0] {
        assert_eq!(
            tree.try_remove_masked(&mut context, 1 << LOW, steal_mask),
            None
        );
    }

    // In the order of their adds, as above.
    for index in spilled {
        assert_eq!(
            tree.try_remove_masked(&mut context, 1 << LOW, 1 << 1),
            Some(jobs.joblets.get(index))
        );
    }

    assert_eq!(tree.stats().num_spilled_joblets, 0);
    assert_eq!(
        jobs.drain(&tree, &mut context, 1 << HIGH, ALL_SUBTREES),
        in_order(num_resident, &[HIGH])
    );

    assert_empty(&tree, [&mut context, &mut other_context]);
}

fn contains_and_contains_below_report_resident_and_spilled_work<S: TestSettings>() {
    const PAST_LAST_PRIORITY: u32 = NUM_PRIORITIES as u32;

    let jobs = Jobs::new(2 * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE + 8);
    let tree = TestTree::<S>::new(2).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    let mut other_context = TestContext::with_subtree(&tree, 1);

    let assert_has_no_work = || {
        assert!(tree.is_empty());
        assert!(!tree.contains(ALL_PRIORITIES));
        assert!(!tree.contains(0));
        assert!(!tree.contains_below(PAST_LAST_PRIORITY));
    };
    let assert_has_low_work_only = || {
        assert!(!tree.is_empty());
        assert!(tree.contains(ALL_PRIORITIES));
        assert!(tree.contains(1 << LOW));
        assert!(tree.contains(1 << HIGH | 1 << LOW));
        assert!(!tree.contains(1 << REALTIME | 1 << HIGH | 1 << NORMAL));
        assert!(!tree.contains(0));
        assert!(!tree.contains_below(LOW));
        assert!(tree.contains_below(PAST_LAST_PRIORITY));
    };

    assert_has_no_work();

    jobs.add(&tree, &mut context, 0..1, LOW);
    assert_has_low_work_only();

    assert_eq!(tree.try_remove(&mut context), Some(jobs.joblets.get(0)));
    // Clears the bit that a deferred clear left.
    assert_eq!(tree.try_remove(&mut context), None);
    assert_has_no_work();

    // More than the tree holds, so that some of the work is spilled.
    jobs.add(&tree, &mut context, 0..jobs.joblets.len(), LOW);
    assert_has_low_work_only();

    while tree.try_remove(&mut other_context).is_some() {}

    assert_empty(&tree, [&mut context, &mut other_context]);
    assert!(tree.is_empty());
}

fn try_remove_final_clears_local_stale_bits_and_reaches_remote_work<S: TestSettings>() {
    let joblets = Joblets::new(3);
    let tree = TestTree::<S>::new(2).unwrap();
    let mut local_context = TestContext::with_subtree(&tree, 0);
    let mut remote_context = TestContext::with_subtree(&tree, 1);

    // Leaves stale bits at two priorities of subtree 0.
    let local_jobs = [(joblets.get(0), REALTIME), (joblets.get(1), HIGH)];
    for (joblet, priority) in local_jobs {
        add(&tree, &mut local_context, joblet, priority);
    }
    for (joblet, _) in local_jobs {
        assert_eq!(tree.try_remove(&mut local_context), Some(joblet));
    }

    let remote_job = joblets.get(2);
    add(&tree, &mut remote_context, remote_job, HIGH);

    // The first call alone clears both stale bits and steals the remote job.
    for (priority_mask, expected) in [
        (FOREGROUND, Some(remote_job)),
        (FOREGROUND, None),
        (0, None),
    ] {
        assert_eq!(
            tree.try_remove_final(&mut local_context, priority_mask, ALL_SUBTREES),
            expected
        );
    }

    assert_empty(&tree, [&mut local_context, &mut remote_context]);
}

/// Only with the default settings: without the validation of contexts, a release build has no check to trip.
#[test]
fn priority_mask_rejects_a_context_of_another_tree() {
    let joblet = Joblet::new();
    let first_tree = TestTree::<Defaults>::new(1).unwrap();
    let second_tree = TestTree::<Defaults>::new(1).unwrap();
    let mut context = TestContext::new(&first_tree);

    add(&first_tree, &mut context, NonNull::from(&joblet), NORMAL);

    assert!(panics(|| {
        second_tree.try_remove_masked(&mut context, ALL_PRIORITIES, ALL_SUBTREES);
    }));
    assert_eq!(
        first_tree.try_remove_masked(&mut context, ALL_PRIORITIES, ALL_SUBTREES),
        Some(NonNull::from(&joblet))
    );

    assert_empty(&first_tree, [&mut context]);
}

const NUM_STRESS_WORKERS: u32 = 4;

/// Four workers, each with its own subtree and masks, remove joblets and add them back at random priorities, eight
/// rounds each. The tree starts full, so that spill lists take part.
///
/// Together the masks have to cover every priority and subtree, or work is left that no worker may take.
fn run_masked_workers<S: TestSettings>(masks: [(u32, u64); NUM_STRESS_WORKERS as usize]) {
    const NUM_ROUNDS: u32 = 8;
    const TIMEOUT: Duration = Duration::from_secs(60);

    let num_joblets = NUM_STRESS_WORKERS * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE + 2000;

    let jobs = Jobs::new(num_joblets);
    let num_runs: Vec<_> = (0..num_joblets).map(|_| AtomicU32::new(0)).collect();

    let tree = TestTree::<S>::new(NUM_STRESS_WORKERS).unwrap();
    let mut contexts: Vec<_> = (0..NUM_STRESS_WORKERS)
        .map(|worker_index| TestContext::with_subtree(&tree, worker_index))
        .collect();

    let mut random = Random::new(1234);
    for index in 0..num_joblets {
        let context = &mut contexts[(index % NUM_STRESS_WORKERS) as usize];
        jobs.add(&tree, context, index..index + 1, random.priority());
    }
    assert!(tree.stats().num_spilled_joblets > 0);

    let num_completed = AtomicU32::new(0);
    let num_outside_mask = AtomicU32::new(0);
    let num_ready = AtomicU32::new(0);
    let deadline = Instant::now() + TIMEOUT;

    let work = |context: &mut TestContext<'_, S>, priority_mask: u32, steal_mask: u64| {
        let mut random = Random::new(u64::from(context.subtree_index()) + 1);
        let mut num_misses = 0_u32;

        // Start together, to contend from the first removal on.
        wait_for_all(&num_ready, NUM_STRESS_WORKERS);

        while num_completed.load(Relaxed) < num_joblets {
            let Some(joblet) = tree.try_remove_masked(context, priority_mask, steal_mask) else {
                // Work that nobody finds would keep the workers here for ever. The count tells afterwards.
                num_misses = num_misses.wrapping_add(1);
                if num_misses.trailing_zeros() >= 16 && Instant::now() > deadline {
                    break;
                }
                continue;
            };

            let index = jobs.joblets.index_of(joblet);

            if priority_mask >> jobs.priority_of(index) & 1 == 0 {
                num_outside_mask.fetch_add(1, Relaxed);
            }

            if num_runs[index as usize].fetch_add(1, Relaxed) + 1 < NUM_ROUNDS {
                jobs.add(&tree, context, index..index + 1, random.priority());
            } else {
                num_completed.fetch_add(1, Relaxed);
            }
        }

        context.flush();
    };

    std::thread::scope(|scope| {
        for (context, (priority_mask, steal_mask)) in contexts.iter_mut().zip(masks) {
            let work = &work;
            scope.spawn(move || work(context, priority_mask, steal_mask));
        }
    });

    assert_eq!(num_completed.into_inner(), num_joblets, "lost joblets");
    assert_eq!(num_outside_mask.into_inner(), 0);
    assert!(
        num_runs
            .into_iter()
            .all(|num_runs| num_runs.into_inner() == NUM_ROUNDS)
    );

    assert_empty(&tree, []);
}

/// A pair of workers for the realtime and high work, and a pair for the normal and low work, over all subtrees.
fn priority_masks_lose_no_joblet_against_concurrent_removals<S: TestSettings>() {
    run_masked_workers::<S>([
        (FOREGROUND, ALL_SUBTREES),
        (FOREGROUND, ALL_SUBTREES),
        (BACKGROUND, ALL_SUBTREES),
        (BACKGROUND, ALL_SUBTREES),
    ]);
}

fn steal_masks_lose_no_joblet_against_concurrent_removals<S: TestSettings>() {
    // A ring: every worker steals from the next subtree only.
    run_masked_workers::<S>([
        (ALL_PRIORITIES, 1 << 1),
        (ALL_PRIORITIES, 1 << 2),
        (ALL_PRIORITIES, 1 << 3),
        (ALL_PRIORITIES, 1 << 0),
    ]);
}

fn priority_and_steal_masks_lose_no_joblet_against_concurrent_removals<S: TestSettings>() {
    // Each pair of workers still reaches every subtree: its own ones, and these.
    run_masked_workers::<S>([
        (FOREGROUND, 1 << 1 | 1 << 2),
        (FOREGROUND, 1 << 0 | 1 << 3),
        (BACKGROUND, 1 << 3 | 1 << 0),
        (BACKGROUND, 1 << 2 | 1 << 1),
    ]);
}
