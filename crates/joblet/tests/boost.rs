// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_tree_boost.cpp`.
//!
//!
//! They cover which priorities a boost raises, that the joblets keep their entries, the progress of the cursor, the
//! boosts of the spill lists, and removals that run at the same time.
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
    Joblets, NUM_PRIORITIES, Random, TestContext, TestSettings, TestTree, add, add_range,
    assert_each_removed_once, assert_empty, drain, flushed_stats, num_accounted_entries,
    variant_tests,
};
use joblet::{BoostContext, Priority};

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

fn contains_below_is_strict<S: TestSettings>() {
    const NORMAL: u32 = 0;
    const REALTIME: u32 = 1;

    let joblets = Joblets::new(2);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    let contains_below = || [0, 1, 2, 3].map(|priority| tree.contains_below(priority));

    assert_eq!(contains_below(), [false; NUM_PRIORITIES]);

    // The result is strict: a priority never matches its own joblets.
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
    // Nothing is more important than realtime, so its result is always false.
    assert_eq!(contains_below(), [false, true, true, true]);

    // The drained tree is not checked: a deferred clear leaves parent bits set until the next add, so it may report
    // work that is gone.
    assert_eq!(drain(&tree, &mut context, &joblets), [REALTIME, NORMAL]);
}

fn nothing_to_boost_without_more_important_work<S: TestSettings>() {
    let joblets = Joblets::new(100);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    // A boost does nothing on an empty tree.
    assert_eq!(tree.boost_n(&mut boost_context, 64), 0);

    add_range(&tree, &mut context, &joblets, 0..100, Priority::Low);

    // Nor does it when no more important work waits.
    assert_eq!(tree.boost_n(&mut boost_context, 64), 0);

    let stats = tree.stats();
    assert_eq!(stats.num_joblets, [0, 0, 0, 100]);
    assert_eq!(stats.num_total_joblets, 100);

    assert_each_removed_once(drain(&tree, &mut context, &joblets), 0..100);
}

fn raises_a_waiting_priority_by_one<S: TestSettings>() {
    let joblets = Joblets::new(15);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    add_range(&tree, &mut context, &joblets, 0..5, Priority::Normal);
    add_range(&tree, &mut context, &joblets, 5..15, Priority::Low);

    // Nothing waits above normal, so only the low joblets move, and no more than the requested number.
    assert_eq!(tree.boost_n(&mut boost_context, 4), 4);

    let stats = tree.stats();
    assert_eq!(stats.num_joblets, [0, 0, 9, 6]);
    assert_eq!(stats.num_total_joblets, 15);

    // A boost moves work bits in place and leaves the entries alone, so the accounting still balances.
    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    assert_each_removed_once(drain(&tree, &mut context, &joblets), 0..15);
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

    // High never rises to realtime. Normal goes before low, so a low joblet moves up by one priority per call at most.
    assert_eq!(tree.boost_n(&mut boost_context, 100), 7 + 11);
    assert_eq!(tree.stats().num_joblets, [1, 3 + 7, 11, 0]);

    // The second call raises the same joblets from normal to high, and still stops below realtime.
    assert_eq!(tree.boost_n(&mut boost_context, 100), 11);
    assert_eq!(tree.stats().num_joblets, [1, 3 + 7 + 11, 0, 0]);

    assert_eq!(tree.boost_n(&mut boost_context, 100), 0);

    let removed = drain(&tree, &mut context, &joblets);
    assert_eq!(removed[0], 0);
    assert_each_removed_once(removed, 0..joblets.len());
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

    // The normal joblet and the three boosted ones come first. A boost leaves the entries alone, so the removals return
    // the very joblets that the adds stored.
    let mut removed: Vec<_> = (0..4)
        .map(|_| joblets.index_of(tree.try_remove(&mut context).unwrap()))
        .collect();

    assert!(removed.contains(&NORMAL));
    assert_eq!(tree.stats().num_joblets, [0, 0, 0, 5]);

    removed.extend(drain(&tree, &mut context, &joblets));
    assert_each_removed_once(removed, 0..NORMAL + 1);
}

// The next two tests boost one joblet per turn, remove it, and add it back as low. The flush before the add returns
// the entry to the tree, so that the joblet goes back where it was: a boost without a cursor would find it again.

/// Two leaves of low joblets wait behind one normal joblet.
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
    assert_each_removed_once(drain(&tree, &mut context, &joblets), 0..num_low + 1);
}

/// The low joblets are in two subtrees, and the normal one is in a third. The cursor has to advance across the
/// subtrees, instead of going around inside subtree 0.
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

        // The context that added the joblet returns its entry, so that the joblet goes back there.
        let owner = &mut contexts[(boosted / num_low_per_subtree) as usize];
        owner.flush();
        add(&tree, owner, joblets.get(boosted), Priority::Low.into());
    }

    assert_eq!(num_boosts, vec![1; num_low as usize]);
    assert_each_removed_once(drain(&tree, &mut contexts[0], &joblets), 0..num_low + 1);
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

    // More boosts than there are low joblets in the entries, so that the rest of them goes to the spilled ones.
    let num_boosts = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE - 1 + NUM_SPILLED_TO_BOOST;
    assert_eq!(tree.boost_n(&mut boost_context, num_boosts), num_boosts);

    // A spilled joblet moves from one spill list to another, so as many joblets are spilled as before.
    let stats = tree.stats();
    assert_eq!(stats.num_spilled_joblets, NUM_SPILLED_LOW + 1);
    assert_eq!(
        stats.num_joblets,
        [0, 0, 1 + num_boosts, num_low - num_boosts]
    );
    assert_eq!(stats.num_total_joblets, num_low + 1);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    // Every resident and every spilled joblet comes back exactly once.
    assert_each_removed_once(drain(&tree, &mut context, &joblets), 0..num_low + 1);

    assert_empty(&tree, [&mut context]);
}

/// The low joblets in the entries are more than one full period of boosts can raise. Without the periodic turn of the
/// spill lists, they would take every budget and starve the spilled joblets.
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

    // The first call raises low to normal. Each later one raises normal to high, and low to normal. The last one of the
    // period looks at the spill lists first.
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

    // The high joblets come out first, and each removal seats the most important spilled joblet. So the spilled joblets
    // that were boosted to normal enter at normal, and come out before the other low joblets.
    let removed = drain(&tree, &mut context, &joblets);
    let num_spilled_raised = removed[..(1 + period * BUDGET) as usize]
        .iter()
        .filter(|&&index| (num_resident..num_low).contains(&index))
        .count();

    // The single turn of the spill lists raised exactly the budget.
    assert_eq!(num_spilled_raised, BUDGET as usize);
    assert_each_removed_once(removed, 0..num_low + 1);

    assert_empty(&tree, [&mut context]);
}

/// Two workers remove joblets and add them back at random priorities, while a heartbeat thread boosts.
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

    // Joblets of every priority before the threads start, so that the first boost finds a mix.
    let mut random = Random::new(1234);

    for index in 0..num_joblets {
        let context = &mut contexts[(index % NUM_WORKERS) as usize];
        add(&tree, context, joblets.get(index), random.priority());
    }

    let num_completed = AtomicU32::new(0);
    let num_unknown = AtomicU32::new(0);
    let has_boosted = AtomicBool::new(false);

    let run_worker = |mut context: TestContext<'_, S>, mut random: Random| {
        // The workers must not finish before the heartbeat runs.
        while !has_boosted.load(Ordering::Acquire) {
            std::thread::yield_now();
        }

        while num_completed.load(Ordering::Relaxed) < num_joblets {
            let Some(joblet) = tree.try_remove(&mut context) else {
                continue;
            };

            let Some(index) = joblets.try_index_of(joblet) else {
                // A panic would leave the other worker waiting for it forever.
                num_unknown.fetch_add(1, Ordering::Relaxed);
                continue;
            };

            if num_runs[index as usize].fetch_add(1, Ordering::Relaxed) + 1 < NUM_ROUNDS {
                add(&tree, &mut context, joblet, random.priority());
            } else {
                num_completed.fetch_add(1, Ordering::Relaxed);
            }
        }
    };

    // This thread is the heartbeat.
    let num_boosted = std::thread::scope(|scope| {
        let workers: Vec<_> = (1..)
            .zip(contexts)
            .map(|(seed, context)| scope.spawn(move || run_worker(context, Random::new(seed))))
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
    // The heartbeat raised work during the run.
    assert_ne!(num_boosted, 0);

    assert_empty(&tree, []);
}
