//! Port of `tests/sources/test_joblet_tree_boost.cpp`.
//!
//! Every test case is ported. The checks that a boost context is valid are not: a Rust context is always bound.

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
use std::thread::ScopedJoinHandle;

use common::{
    Joblets, NUM_PRIORITIES, TestContext, TestSettings, TestTree, add, flushed_stats,
    num_accounted_entries, variant_tests,
};
use joblet::{BoostContext, Joblet, Priority};

variant_tests! {
    contains_below_is_strict,
    nothing_to_boost_without_more_important_work,
    raises_a_waiting_priority_by_one,
    raises_one_priority_per_call_and_never_to_realtime,
    boosted_joblets_keep_their_entries,
    visits_every_joblet_before_it_visits_one_twice,
    moves_on_to_the_next_subtree,
    raises_spilled_joblets_after_the_resident_ones,
    reaches_the_spill_lists_while_residents_take_the_whole_budget,
    loses_no_joblet_against_concurrent_removals,
}

/// Adds the joblets of a range of indices at one priority.
fn add_range<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
    indices: core::ops::Range<u32>,
    priority: Priority,
) {
    for index in indices {
        add(tree, context, joblets.get(index), priority.into());
    }
}

/// Removes every joblet and returns their indices, in the order of the removals.
fn drain<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
) -> Vec<u32> {
    core::iter::from_fn(|| tree.try_remove(context))
        .map(|joblet| joblets.index_of(joblet))
        .collect()
}

fn assert_removed_once_each(mut removed: Vec<u32>, num_joblets: u32) {
    removed.sort_unstable();
    assert!(
        removed.iter().copied().eq(0..num_joblets),
        "a joblet was lost or removed twice"
    );
}

fn contains_below_is_strict<S: TestSettings>() {
    const NORMAL: u32 = 0;
    const REALTIME: u32 = 1;

    let joblets = Joblets::new(2);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    let contains_below = || [0, 1, 2, 3].map(|priority| tree.contains_below(priority));

    assert_eq!(contains_below(), [false; NUM_PRIORITIES]);

    // A priority never matches its own joblets.
    add(
        &tree,
        &mut context,
        joblets.get(NORMAL),
        Priority::Normal.into(),
    );
    assert_eq!(contains_below(), [false, false, false, true]);

    add(
        &tree,
        &mut context,
        joblets.get(REALTIME),
        Priority::Realtime.into(),
    );
    assert_eq!(contains_below(), [false, true, true, true]);

    // The drained tree is not checked: a deferred clear leaves parent bits set until the next add.
    assert_eq!(drain(&tree, &mut context, &joblets), [REALTIME, NORMAL]);
}

fn nothing_to_boost_without_more_important_work<S: TestSettings>() {
    let joblets = Joblets::new(100);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    assert_eq!(tree.boost_n(&mut boost_context, 64), 0);

    add_range(&tree, &mut context, &joblets, 0..100, Priority::Low);

    assert_eq!(tree.boost_n(&mut boost_context, 64), 0);

    let stats = tree.stats();
    assert_eq!(stats.num_joblets, [0, 0, 0, 100]);
    assert_eq!(stats.num_total_joblets, 100);

    assert_removed_once_each(drain(&tree, &mut context, &joblets), 100);
}

fn raises_a_waiting_priority_by_one<S: TestSettings>() {
    let joblets = Joblets::new(15);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    add_range(&tree, &mut context, &joblets, 0..5, Priority::Normal);
    add_range(&tree, &mut context, &joblets, 5..15, Priority::Low);

    // Nothing waits above normal, so only the low joblets move.
    assert_eq!(tree.boost_n(&mut boost_context, 4), 4);

    let stats = tree.stats();
    assert_eq!(stats.num_joblets, [0, 0, 9, 6]);
    assert_eq!(stats.num_total_joblets, 15);

    // A boost moves work bits and leaves the entries alone.
    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    assert_removed_once_each(drain(&tree, &mut context, &joblets), 15);
}

fn raises_one_priority_per_call_and_never_to_realtime<S: TestSettings>() {
    let joblets = Joblets::new(1 + 3 + 7 + 11);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    // The realtime joblet makes every other one wait.
    add_range(&tree, &mut context, &joblets, 0..1, Priority::Realtime);
    add_range(&tree, &mut context, &joblets, 1..4, Priority::High);
    add_range(&tree, &mut context, &joblets, 4..11, Priority::Normal);
    add_range(&tree, &mut context, &joblets, 11..22, Priority::Low);

    // Normal goes before low, so no low joblet moves twice in the first call.
    assert_eq!(tree.boost_n(&mut boost_context, 100), 7 + 11);
    assert_eq!(tree.stats().num_joblets, [1, 3 + 7, 11, 0]);

    assert_eq!(tree.boost_n(&mut boost_context, 100), 11);
    assert_eq!(tree.stats().num_joblets, [1, 3 + 7 + 11, 0, 0]);

    assert_eq!(tree.boost_n(&mut boost_context, 100), 0);

    let removed = drain(&tree, &mut context, &joblets);
    assert_eq!(removed[0], 0);
    assert_removed_once_each(removed, 1 + 3 + 7 + 11);
}

fn boosted_joblets_keep_their_entries<S: TestSettings>() {
    const NORMAL: u32 = 8;

    let joblets = Joblets::new(NORMAL + 1);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    add_range(
        &tree,
        &mut context,
        &joblets,
        NORMAL..NORMAL + 1,
        Priority::Normal,
    );
    add_range(&tree, &mut context, &joblets, 0..NORMAL, Priority::Low);

    assert_eq!(tree.boost_n(&mut boost_context, 3), 3);

    // The normal joblet and the three boosted ones come first.
    let mut removed: Vec<_> = (0..4)
        .map(|_| joblets.index_of(tree.try_remove(&mut context).unwrap()))
        .collect();

    assert!(removed.contains(&NORMAL));
    assert_eq!(tree.stats().num_joblets, [0, 0, 0, 5]);

    removed.extend(drain(&tree, &mut context, &joblets));
    assert_removed_once_each(removed, NORMAL + 1);
}

// The next two tests boost one joblet per turn, remove it, and add it back as low. The flush before the add returns
// the entry to the tree, so that the joblet goes back where it was: a boost without a cursor would find it again.

fn visits_every_joblet_before_it_visits_one_twice<S: TestSettings>() {
    let num_low = 2 * S::NUM_JOBLETS_PER_LEAF_NODE;
    let normal = num_low;

    let joblets = Joblets::new(num_low + 1);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    add_range(
        &tree,
        &mut context,
        &joblets,
        normal..normal + 1,
        Priority::Normal,
    );
    add_range(&tree, &mut context, &joblets, 0..num_low, Priority::Low);

    let mut num_boosts = vec![0; num_low as usize];

    for _ in 0..num_low {
        assert_eq!(tree.boost_n(&mut boost_context, 1), 1);

        let boosted = loop {
            let index = joblets.index_of(tree.try_remove(&mut context).unwrap());

            if index != normal {
                break index;
            }

            // Put it back at once, so that the low joblets keep waiting.
            context.flush();
            add(
                &tree,
                &mut context,
                joblets.get(normal),
                Priority::Normal.into(),
            );
        };

        num_boosts[boosted as usize] += 1;

        context.flush();
        add(
            &tree,
            &mut context,
            joblets.get(boosted),
            Priority::Low.into(),
        );
    }

    assert_eq!(num_boosts, vec![1; num_low as usize]);
    assert_removed_once_each(drain(&tree, &mut context, &joblets), num_low + 1);
}

fn moves_on_to_the_next_subtree<S: TestSettings>() {
    let num_low_per_subtree = S::NUM_JOBLETS_PER_LEAF_NODE;
    let num_low = 2 * num_low_per_subtree;
    let normal = num_low;

    let joblets = Joblets::new(num_low + 1);
    let tree = TestTree::<S>::new(3).unwrap();
    let mut contexts = [0, 1, 2].map(|index| TestContext::with_subtree(&tree, index));
    let mut boost_context = BoostContext::new(&tree);

    add(
        &tree,
        &mut contexts[2],
        joblets.get(normal),
        Priority::Normal.into(),
    );

    for index in 0..num_low {
        let context = &mut contexts[(index / num_low_per_subtree) as usize];
        add(&tree, context, joblets.get(index), Priority::Low.into());
    }

    let mut num_boosts = vec![0; num_low as usize];

    for _ in 0..num_low {
        assert_eq!(tree.boost_n(&mut boost_context, 1), 1);

        // Context 0 finds the boosted joblet at home, or steals the normal one when the boost was in subtree 1.
        let mut boosted = joblets.index_of(tree.try_remove(&mut contexts[0]).unwrap());

        if boosted == normal {
            contexts[2].flush();
            add(
                &tree,
                &mut contexts[2],
                joblets.get(normal),
                Priority::Normal.into(),
            );

            boosted = joblets.index_of(tree.try_remove(&mut contexts[1]).unwrap());
        }

        num_boosts[boosted as usize] += 1;

        let owner = &mut contexts[(boosted / num_low_per_subtree) as usize];
        owner.flush();
        add(&tree, owner, joblets.get(boosted), Priority::Low.into());
    }

    assert_eq!(num_boosts, vec![1; num_low as usize]);
    assert_removed_once_each(drain(&tree, &mut contexts[0], &joblets), num_low + 1);
}

fn raises_spilled_joblets_after_the_resident_ones<S: TestSettings>() {
    const NUM_SPILLED_LOW: u32 = 200;
    const NUM_SPILLED_TO_BOOST: u32 = 50;

    let num_low = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE + NUM_SPILLED_LOW;
    let normal = num_low;

    let joblets = Joblets::new(num_low + 1);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    // The normal joblet evicts one more low joblet from the full subtree.
    add_range(&tree, &mut context, &joblets, 0..num_low, Priority::Low);
    add_range(
        &tree,
        &mut context,
        &joblets,
        normal..normal + 1,
        Priority::Normal,
    );

    let stats = tree.stats();
    assert_eq!(stats.num_spilled_joblets, NUM_SPILLED_LOW + 1);
    assert_eq!(stats.num_joblets, [0, 0, 1, num_low]);

    let num_boosts = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE - 1 + NUM_SPILLED_TO_BOOST;
    assert_eq!(tree.boost_n(&mut boost_context, num_boosts), num_boosts);

    // A spilled joblet moves from one spill list to another.
    let stats = tree.stats();
    assert_eq!(stats.num_spilled_joblets, NUM_SPILLED_LOW + 1);
    assert_eq!(
        stats.num_joblets,
        [0, 0, 1 + num_boosts, num_low - num_boosts]
    );
    assert_eq!(stats.num_total_joblets, num_low + 1);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    assert_removed_once_each(drain(&tree, &mut context, &joblets), num_low + 1);

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

fn reaches_the_spill_lists_while_residents_take_the_whole_budget<S: TestSettings>() {
    const NUM_SPILLED_LOW: u32 = 64;
    const BUDGET: u32 = 16;

    const {
        assert!(
            S::BOOST_SPILLED_FIRST_PERIOD * BUDGET < TestTree::<S>::NUM_JOBLETS_PER_SUBTREE,
            "the resident joblets must outlast one period"
        );
    }

    let period = S::BOOST_SPILLED_FIRST_PERIOD;
    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_low = num_resident + NUM_SPILLED_LOW;
    let high = num_low;

    let joblets = Joblets::new(num_low + 1);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    add_range(&tree, &mut context, &joblets, 0..num_low, Priority::Low);
    add_range(
        &tree,
        &mut context,
        &joblets,
        high..high + 1,
        Priority::High,
    );

    assert_eq!(tree.stats().num_spilled_joblets, NUM_SPILLED_LOW + 1);

    // Later calls also raise what the call before them raised to normal. The last one of the period looks at the
    // spill lists first.
    assert_eq!(tree.boost_n(&mut boost_context, BUDGET), BUDGET);

    for _ in 1..period {
        assert_eq!(tree.boost_n(&mut boost_context, BUDGET), 2 * BUDGET);
    }

    let stats = tree.stats();
    assert_eq!(
        stats.num_joblets[Priority::High as usize],
        1 + (period - 1) * BUDGET
    );
    assert_eq!(stats.num_joblets[Priority::Normal as usize], BUDGET);
    assert_eq!(stats.num_spilled_joblets, NUM_SPILLED_LOW + 1);

    // Removals seat the most important spilled joblets, so the boosted ones come out before the other low joblets.
    let removed = drain(&tree, &mut context, &joblets);
    let num_spilled_raised = removed[..(1 + period * BUDGET) as usize]
        .iter()
        .filter(|&&index| (num_resident..num_low).contains(&index))
        .count();

    assert_eq!(num_spilled_raised, BUDGET as usize);
    assert_removed_once_each(removed, num_low + 1);

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

/// A xorshift generator: the C++ test draws its priorities from `std::mt19937`.
struct RandomPriorities(u32);

impl RandomPriorities {
    const fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;

        (self.0 >> 16) % NUM_PRIORITIES as u32
    }
}

fn loses_no_joblet_against_concurrent_removals<S: TestSettings>() {
    const NUM_WORKERS: u32 = 2;
    const NUM_ROUNDS: u32 = 16;

    // More than the tree holds, so that the boosts race against the drains of the spill lists too.
    let num_joblets = NUM_WORKERS * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE + 2000;

    let joblets = Joblets::new(num_joblets);
    let num_runs: Vec<_> = (0..num_joblets).map(|_| AtomicU32::new(0)).collect();

    let tree = TestTree::<S>::new(NUM_WORKERS).unwrap();
    let mut contexts = [0, 1].map(|index| TestContext::with_subtree(&tree, index));
    let mut boost_context = BoostContext::new(&tree);

    let mut priorities = RandomPriorities(1234);

    for index in 0..num_joblets {
        let context = &mut contexts[(index % NUM_WORKERS) as usize];
        add(&tree, context, joblets.get(index), priorities.next());
    }

    let num_completed = AtomicU32::new(0);
    let num_unknown = AtomicU32::new(0);
    let has_boosted = AtomicBool::new(false);

    let run_worker = |mut context: TestContext<'_, S>, mut priorities: RandomPriorities| {
        // The workers must not finish before the heartbeat runs.
        while !has_boosted.load(Ordering::Acquire) {
            std::thread::yield_now();
        }

        while num_completed.load(Ordering::Relaxed) < num_joblets {
            let Some(joblet) = tree.try_remove(&mut context) else {
                continue;
            };

            let Some(num_runs) = num_runs.get(index_of_any(&joblets, joblet)) else {
                num_unknown.fetch_add(1, Ordering::Relaxed);
                continue;
            };

            if num_runs.fetch_add(1, Ordering::Relaxed) + 1 < NUM_ROUNDS {
                add(&tree, &mut context, joblet, priorities.next());
            } else {
                num_completed.fetch_add(1, Ordering::Relaxed);
            }
        }
    };

    // This thread is the heartbeat.
    let num_boosted = std::thread::scope(|scope| {
        let workers: Vec<_> = (1..)
            .zip(contexts)
            .map(|(seed, context)| scope.spawn(move || run_worker(context, RandomPriorities(seed))))
            .collect();

        let mut num_boosted = 0;

        while !workers.iter().all(ScopedJoinHandle::is_finished) {
            num_boosted += u64::from(tree.boost_n(&mut boost_context, 16));
            has_boosted.store(true, Ordering::Release);
        }

        num_boosted
    });

    assert_eq!(num_unknown.into_inner(), 0);
    assert_eq!(num_completed.into_inner(), num_joblets);
    assert!(
        num_runs
            .into_iter()
            .all(|num_runs| num_runs.into_inner() == NUM_ROUNDS)
    );
    assert_ne!(num_boosted, 0);

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());
}

/// Returns the index of a joblet, past the end for an address that is not one of `joblets`.
///
/// A worker counts such an address and goes on: a panic would leave the other workers waiting for it forever.
fn index_of_any(joblets: &Joblets, joblet: core::ptr::NonNull<Joblet>) -> usize {
    joblet
        .addr()
        .get()
        .wrapping_sub(joblets.get(0).addr().get())
        / size_of::<Joblet>()
}
