//! Port of `tests/sources/test_joblet_tree_starved_removal.cpp`.
//!
//! With [`TreeSettings::STARVED_REMOVAL_PERIOD`], one removal in so many serves a lower priority that waits. It never
//! passes over priority 0, takes turns between the priorities that wait, reaches the spill lists, and every context
//! can turn it off.
//!
//! Not ported: that a period survives a repeated `initialize` of its context, because a context is bound once, and the
//! static assertion that `set_starved_removal_period` does not exist without the setting, because here it exists and
//! fails to compile when it is called.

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
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use common::{Joblets, NUM_PRIORITIES, TestContext, TestSettings, TestTree, add, flushed_stats};
use joblet::{Joblet, MAX_PRIORITIES, Priority, ThreadContext, Tree, TreeSettings, tree_settings};

/// Declares settings with the defaults, and the same settings with every option flipped.
macro_rules! settings_and_flipped {
    ($name:ident, $flipped:ident { $($body:tt)* }) => {
        tree_settings! {
            struct $name { $($body)* }
        }
        tree_settings! {
            struct $flipped {
                $($body)*
                const FREE_ENTRY_RELEASE_CACHE: bool = false;
                const FREE_ENTRY_CACHE_BY_POINTER: bool =
                    !<common::Defaults as TreeSettings>::FREE_ENTRY_CACHE_BY_POINTER;
                const DEFER_CACHED_LEAF_CLEAR: bool = false;
                const SPLIT_DRAIN: bool = false;
                const RELAXED_PRIORITY_WALK: bool =
                    !<common::Defaults as TreeSettings>::RELAXED_PRIORITY_WALK;
                const CONTEXT_VALIDATION: joblet::ContextValidation =
                    <common::NoValidateContext as TreeSettings>::CONTEXT_VALIDATION;
            }
        }
    };
}

const TEST_PERIOD: u32 = 8;

settings_and_flipped! {
    Starved, StarvedFlipped {
        const STARVED_REMOVAL_PERIOD: u32 = TEST_PERIOD;
    }
}

/// Runs every `fn name<S>()` with the default settings and with the flipped ones.
macro_rules! settings_tests {
    ([$defaults:ident, $flipped:ident] $($name:ident),* $(,)?) => {
        $(
            mod $name {
                #[test]
                fn defaults() {
                    super::$name::<super::$defaults>();
                }

                #[test]
                fn flipped() {
                    super::$name::<super::$flipped>();
                }
            }
        )*
    };
}

settings_tests! {
    [Starved, StarvedFlipped]
    serves_a_waiting_priority_once_a_period,
    serves_every_waiting_joblet_in_turn,
    never_passes_over_priority_0,
    rotates_between_the_waiting_priorities,
    takes_spilled_joblets_of_the_served_priority_oldest_first,
    takes_waiting_work_from_another_subtree,
    keeps_the_order_strict_for_a_context_with_a_period_of_0,
    rotates_at_other_counts_of_priorities,
    loses_no_joblet_against_concurrent_removals,
    under_a_priority_mask_serves_only_the_priorities_of_the_mask,
    under_a_priority_mask_keeps_the_order_strict_for_a_context_with_a_period_of_0,
    under_a_priority_mask_takes_spilled_joblets_of_the_served_priority_oldest_first,
    under_a_steal_mask_serves_only_the_subtrees_of_the_mask,
}

// The setting does not make a context larger.
const _: () = assert!(
    size_of::<TestContext<'_, Starved>>() == size_of::<TestContext<'_, common::Defaults>>()
);

const REALTIME: u32 = Priority::Realtime as u32;
const HIGH: u32 = Priority::High as u32;
const NORMAL: u32 = Priority::Normal as u32;
const LOW: u32 = Priority::Low as u32;

const HIGH_AND_LOW_MASK: u32 = (1 << HIGH) | (1 << LOW);

/// The length of the stream of high priority work that the other priorities wait behind.
const NUM_STREAM: u32 = 64;

/// Joblets, and the priority that the test adds each of them at.
struct Work {
    joblets: Joblets,
    priorities: Vec<u32>,
}

impl Work {
    /// Creates runs of joblets of one priority, from pairs of a length and a priority.
    fn new(runs: &[(u32, u32)]) -> Self {
        let priorities: Vec<_> = runs
            .iter()
            .flat_map(|&(num_joblets, priority)| (0..num_joblets).map(move |_| priority))
            .collect();

        Self {
            joblets: Joblets::new(priorities.len() as u32),
            priorities,
        }
    }

    const fn len(&self) -> u32 {
        self.joblets.len()
    }

    fn priority_of(&self, joblet: NonNull<Joblet>) -> u32 {
        self.priorities[self.joblets.index_of(joblet) as usize]
    }

    fn add<const N: usize, S: TestSettings>(
        &self,
        tree: &Tree<N, S>,
        context: &mut ThreadContext<'_, N, S>,
        indices: Range<u32>,
    ) {
        for index in indices {
            let priority = self.priorities[index as usize];
            add(tree, context, self.joblets.get(index), priority);
        }
    }
}

/// Calls `remove` `num_calls` times, and adds the high priority joblets back.
///
/// Returns the number of the call, from 1, and the index of every other joblet.
fn run_stream<const N: usize, S: TestSettings>(
    tree: &Tree<N, S>,
    context: &mut ThreadContext<'_, N, S>,
    work: &Work,
    num_calls: u32,
    remove: impl Fn(&mut ThreadContext<'_, N, S>) -> Option<NonNull<Joblet>>,
) -> Vec<(u32, u32)> {
    (1..=num_calls)
        .filter_map(|call| {
            let joblet = remove(context).expect("the stream never ends");

            if work.priority_of(joblet) == HIGH {
                add(tree, context, joblet, HIGH);
                None
            } else {
                Some((call, work.joblets.index_of(joblet)))
            }
        })
        .collect()
}

/// Checks that the calls at the end of each period served these priorities, and no other call did.
fn assert_served(
    served: &[(u32, u32)],
    work: &Work,
    period: u32,
    expected_priorities: impl IntoIterator<Item = u32>,
) {
    let served = served
        .iter()
        .map(|&(call, index)| (call, work.priorities[index as usize]));
    let expected = (1..).map(|turn| turn * period).zip(expected_priorities);

    assert_eq!(served.collect::<Vec<_>>(), expected.collect::<Vec<_>>());
}

fn drain_and_count<const N: usize, S: TestSettings>(
    tree: &Tree<N, S>,
    context: &mut ThreadContext<'_, N, S>,
) -> u32 {
    core::iter::from_fn(|| tree.try_remove(context)).count() as u32
}

/// Checks that the tree is empty, and that every entry came back. The other contexts must be flushed.
fn assert_tree_is_empty<const N: usize, S: TestSettings>(
    tree: &Tree<N, S>,
    context: &mut ThreadContext<'_, N, S>,
) {
    let stats = flushed_stats(tree, &mut [context]);

    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

fn serves_a_waiting_priority_once_a_period<S: TestSettings>() {
    const NUM_LOW: u32 = 4;

    let work = Work::new(&[(NUM_STREAM, HIGH), (NUM_LOW, LOW)]);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    assert_eq!(context.starved_removal_period(), TEST_PERIOD);

    work.add(&tree, &mut context, 0..work.len());

    let served = run_stream(&tree, &mut context, &work, 10 * TEST_PERIOD, |context| {
        tree.try_remove(context)
    });
    assert_served(&served, &work, TEST_PERIOD, [LOW; NUM_LOW as usize]);

    assert_eq!(drain_and_count(&tree, &mut context), NUM_STREAM);
    assert_tree_is_empty(&tree, &mut context);
}

fn serves_every_waiting_joblet_in_turn<S: TestSettings>() {
    const NUM_LOW: u32 = 16;
    const PERIOD: u32 = 16;
    const NUM_LAPS: u32 = 8;

    let work = Work::new(&[(NUM_STREAM, HIGH), (NUM_LOW, LOW)]);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    context.set_starved_removal_period(PERIOD);

    work.add(&tree, &mut context, 0..work.len());

    // Every joblet goes back, so all the low ones wait all the time. The starved removals have a cursor of their own,
    // without which they would serve the same lane again and again.
    let mut num_served = [0; NUM_LOW as usize];

    for call in 1..=NUM_LAPS * NUM_LOW * PERIOD {
        let joblet = tree.try_remove(&mut context).unwrap();
        let priority = work.priority_of(joblet);

        if priority == LOW {
            assert!(call.is_multiple_of(PERIOD));
            num_served[(work.joblets.index_of(joblet) - NUM_STREAM) as usize] += 1;
        }

        add(&tree, &mut context, joblet, priority);
    }

    assert_eq!(num_served.iter().sum::<u32>(), NUM_LAPS * NUM_LOW);

    if S::FREE_ENTRY_RELEASE_CACHE {
        // A joblet that goes back gets its old entry, so that every lap serves it once.
        assert_eq!(num_served, [NUM_LAPS; NUM_LOW as usize]);
    } else {
        // It may land in front of the cursor, and run twice in one lap.
        assert!(num_served.iter().all(|&count| count >= 1));
    }

    assert_eq!(drain_and_count(&tree, &mut context), work.len());
    assert_tree_is_empty(&tree, &mut context);
}

fn never_passes_over_priority_0<S: TestSettings>() {
    const NUM_REALTIME: u32 = 20;
    const NUM_HIGH: u32 = 10;
    const NUM_LOW: u32 = 5;

    // The least important first, so that the order of the adds is not the expected one.
    let work = Work::new(&[(NUM_LOW, LOW), (NUM_HIGH, HIGH), (NUM_REALTIME, REALTIME)]);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // Every removal is a starved one: they serve low before high, but only once there is no realtime work.
    context.set_starved_removal_period(1);

    work.add(&tree, &mut context, 0..work.len());

    let removed: Vec<_> = core::iter::from_fn(|| tree.try_remove(&mut context))
        .map(|joblet| work.priority_of(joblet))
        .collect();
    let expected = [
        [REALTIME].repeat(NUM_REALTIME as usize),
        [LOW].repeat(NUM_LOW as usize),
        [HIGH].repeat(NUM_HIGH as usize),
    ]
    .concat();
    assert_eq!(removed, expected);

    assert_tree_is_empty(&tree, &mut context);
}

fn rotates_between_the_waiting_priorities<S: TestSettings>() {
    const NUM_WAITING: u32 = 4;
    const PERIOD: u32 = 2;

    let work = Work::new(&[
        (NUM_STREAM, HIGH),
        (NUM_WAITING, NORMAL),
        (NUM_WAITING, LOW),
    ]);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    context.set_starved_removal_period(PERIOD);

    work.add(&tree, &mut context, 0..work.len());

    let num_calls = 4 * NUM_WAITING * PERIOD;
    let served = run_stream(&tree, &mut context, &work, num_calls, |context| {
        tree.try_remove(context)
    });
    let expected = [NORMAL, LOW].repeat(NUM_WAITING as usize);
    assert_served(&served, &work, PERIOD, expected);

    assert_eq!(drain_and_count(&tree, &mut context), NUM_STREAM);
    assert_tree_is_empty(&tree, &mut context);
}

/// Fills a subtree with high priority work so that all the low work spills, and checks that a context which only does
/// starved removals takes it off the spill lists in the order of the adds.
fn check_spilled_joblets_come_oldest_first<S: TestSettings>(
    remove: impl Fn(&TestTree<S>, &mut TestContext<'_, S>) -> Option<NonNull<Joblet>>,
) {
    const NUM_SPILLED: u32 = 16;

    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let work = Work::new(&[(num_resident, HIGH), (NUM_SPILLED, LOW)]);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    context.set_starved_removal_period(1);

    work.add(&tree, &mut context, 0..work.len());
    assert_eq!(tree.stats().num_spilled_joblets, NUM_SPILLED);

    for index in num_resident..work.len() {
        assert_eq!(
            remove(&tree, &mut context),
            Some(work.joblets.get(index)),
            "spilled joblet {index}"
        );
    }

    assert_eq!(tree.stats().num_spilled_joblets, 0);
    assert_eq!(drain_and_count(&tree, &mut context), num_resident);
    assert_tree_is_empty(&tree, &mut context);
}

fn takes_spilled_joblets_of_the_served_priority_oldest_first<S: TestSettings>() {
    check_spilled_joblets_come_oldest_first::<S>(Tree::try_remove);
}

fn takes_waiting_work_from_another_subtree<S: TestSettings>() {
    const NUM_LOW: u32 = 4;

    let work = Work::new(&[(NUM_STREAM, HIGH), (NUM_LOW, LOW)]);
    let tree = TestTree::<S>::new(2).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    let mut other_context = TestContext::with_subtree(&tree, 1);

    work.add(&tree, &mut context, 0..NUM_STREAM);
    work.add(&tree, &mut other_context, NUM_STREAM..work.len());

    let served = run_stream(&tree, &mut context, &work, 10 * TEST_PERIOD, |context| {
        tree.try_remove(context)
    });
    assert_served(&served, &work, TEST_PERIOD, [LOW; NUM_LOW as usize]);

    assert_eq!(drain_and_count(&tree, &mut context), NUM_STREAM);

    other_context.flush();
    assert_tree_is_empty(&tree, &mut context);
}

fn keeps_the_order_strict_for_a_context_with_a_period_of_0<S: TestSettings>() {
    const NUM_LOW: u32 = 4;
    const PERIOD: u32 = 4;

    let work = Work::new(&[(NUM_STREAM, HIGH), (NUM_LOW, LOW)]);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    context.set_starved_removal_period(0);
    assert_eq!(context.starved_removal_period(), 0);

    work.add(&tree, &mut context, 0..work.len());

    let served = run_stream(&tree, &mut context, &work, 100 * TEST_PERIOD, |context| {
        tree.try_remove(context)
    });
    assert_eq!(served, []);

    // A new period starts to count from the call that sets it.
    context.set_starved_removal_period(PERIOD);
    assert_eq!(context.starved_removal_period(), PERIOD);

    let served = run_stream(&tree, &mut context, &work, PERIOD * NUM_LOW, |context| {
        tree.try_remove(context)
    });
    assert_served(&served, &work, PERIOD, [LOW; NUM_LOW as usize]);

    assert_eq!(drain_and_count(&tree, &mut context), NUM_STREAM);
    assert_tree_is_empty(&tree, &mut context);
}

/// Checks the rotation between a priority in the middle and the least important one, behind a stream at priority 1.
fn check_rotation_at_count<const N: usize, S: TestSettings>() {
    const NUM_WAITING: u32 = 3;

    let middle = (N as u32).div_ceil(2);
    let least = N as u32 - 1;

    // With 3 priorities these are the same, so that only one waits.
    let waiting_priorities = if middle == least {
        vec![least]
    } else {
        vec![middle, least]
    };

    let mut runs = vec![(NUM_STREAM, HIGH)];
    runs.extend(
        waiting_priorities
            .iter()
            .map(|&priority| (NUM_WAITING, priority)),
    );

    let work = Work::new(&runs);
    let tree = Tree::<N, S>::new(1).unwrap();
    let mut context = ThreadContext::new(&tree);

    work.add(&tree, &mut context, 0..work.len());

    let num_calls = 4 * NUM_WAITING * TEST_PERIOD;
    let served = run_stream(&tree, &mut context, &work, num_calls, |context| {
        tree.try_remove(context)
    });
    let expected = waiting_priorities.repeat(NUM_WAITING as usize);
    assert_served(&served, &work, TEST_PERIOD, expected);

    assert_eq!(drain_and_count(&tree, &mut context), NUM_STREAM);
    assert_tree_is_empty(&tree, &mut context);
}

fn rotates_at_other_counts_of_priorities<S: TestSettings>() {
    check_rotation_at_count::<3, S>();
    check_rotation_at_count::<5, S>();
    check_rotation_at_count::<8, S>();
    check_rotation_at_count::<MAX_PRIORITIES, S>();
}

/// A small xorshift generator: the test only needs a mix that repeats.
struct Random(u64);

impl Random {
    /// Returns a number below `bound`.
    const fn below(&mut self, bound: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 32) % bound as u64) as u32
    }
}

/// Sets the flag when the thread that holds it panics, so that the others stop to wait for its removals.
struct AbortOnPanic<'a>(&'a AtomicBool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// Starved removals race ordinary ones, steals and the hand over of entries to spilled joblets, in a full tree.
fn loses_no_joblet_against_concurrent_removals<S: TestSettings>() {
    const NUM_WORKERS: u32 = 3;
    const NUM_ROUNDS: u32 = 16;

    let num_joblets = NUM_WORKERS * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE + 2000;

    let joblets = Joblets::new(num_joblets);
    let tree = TestTree::<S>::new(NUM_WORKERS).unwrap();

    let mut contexts: Vec<_> = (0..NUM_WORKERS)
        .map(|worker_index| {
            let mut context = TestContext::with_subtree(&tree, worker_index);

            // Worker 0 stays strict, so that both kinds of removals run at the same time.
            let period = if worker_index == 0 {
                0
            } else {
                worker_index + 1
            };
            context.set_starved_removal_period(period);
            context
        })
        .collect();

    let mut random = Random(4321);

    for index in 0..num_joblets {
        let context = &mut contexts[(index % NUM_WORKERS) as usize];
        let priority = random.below(NUM_PRIORITIES as u32);
        add(&tree, context, joblets.get(index), priority);
    }

    assert!(tree.stats().num_spilled_joblets > 0);

    let num_runs: Vec<_> = (0..num_joblets).map(|_| AtomicU32::new(0)).collect();
    let num_completed = AtomicU32::new(0);
    let num_ready = AtomicU32::new(0);
    let is_aborted = AtomicBool::new(false);

    let work = |mut context: TestContext<'_, S>| {
        let _abort_on_panic = AbortOnPanic(&is_aborted);
        let mut random = Random(u64::from(context.subtree_index()) + 1);

        // Start together, so that no worker drains the tree alone.
        num_ready.fetch_add(1, Ordering::AcqRel);
        while num_ready.load(Ordering::Acquire) != NUM_WORKERS {
            std::thread::yield_now();
        }

        while num_completed.load(Ordering::Relaxed) < num_joblets
            && !is_aborted.load(Ordering::Relaxed)
        {
            let Some(joblet) = tree.try_remove(&mut context) else {
                continue;
            };

            let index = joblets.index_of(joblet) as usize;

            if num_runs[index].fetch_add(1, Ordering::Relaxed) + 1 < NUM_ROUNDS {
                let priority = random.below(NUM_PRIORITIES as u32);
                add(&tree, &mut context, joblet, priority);
            } else {
                num_completed.fetch_add(1, Ordering::Relaxed);
            }
        }
    };

    std::thread::scope(|scope| {
        for context in contexts {
            let work = &work;
            scope.spawn(move || work(context));
        }
    });

    assert_eq!(num_completed.into_inner(), num_joblets);
    assert!(
        num_runs
            .into_iter()
            .all(|count| count.into_inner() == NUM_ROUNDS),
        "a joblet ran too often, and another one not often enough"
    );

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

fn under_a_priority_mask_serves_only_the_priorities_of_the_mask<S: TestSettings>() {
    const NUM_WAITING: u32 = 4;
    const FIRST_LOW: u32 = NUM_STREAM + NUM_WAITING;

    let work = Work::new(&[
        (NUM_STREAM, HIGH),
        (NUM_WAITING, NORMAL),
        (NUM_WAITING, LOW),
        (NUM_WAITING, REALTIME),
    ]);
    let tree = TestTree::<S>::new(2).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    let mut other_context = TestContext::with_subtree(&tree, 1);

    work.add(&tree, &mut context, 0..FIRST_LOW);
    work.add(&tree, &mut other_context, FIRST_LOW..work.len());

    // The starved removals skip the normal work, and the realtime work outside the mask does not hold them back.
    let served = run_stream(&tree, &mut context, &work, 10 * TEST_PERIOD, |context| {
        tree.try_remove_masked(context, HIGH_AND_LOW_MASK, TestTree::<S>::ALL_SUBTREES_MASK)
    });
    assert_served(&served, &work, TEST_PERIOD, [LOW; NUM_WAITING as usize]);

    let num_high = core::iter::from_fn(|| {
        tree.try_remove_masked(&mut context, 1 << HIGH, TestTree::<S>::ALL_SUBTREES_MASK)
    })
    .count();
    assert_eq!(num_high, NUM_STREAM as usize);
    assert_eq!(drain_and_count(&tree, &mut context), 2 * NUM_WAITING);

    other_context.flush();
    assert_tree_is_empty(&tree, &mut context);
}

fn under_a_priority_mask_keeps_the_order_strict_for_a_context_with_a_period_of_0<
    S: TestSettings,
>() {
    const NUM_LOW: u32 = 4;

    let work = Work::new(&[(NUM_STREAM, HIGH), (NUM_LOW, LOW)]);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    context.set_starved_removal_period(0);

    work.add(&tree, &mut context, 0..work.len());

    let served = run_stream(&tree, &mut context, &work, 100 * TEST_PERIOD, |context| {
        tree.try_remove_masked(context, HIGH_AND_LOW_MASK, TestTree::<S>::ALL_SUBTREES_MASK)
    });
    assert_eq!(served, []);

    assert_eq!(drain_and_count(&tree, &mut context), work.len());
    assert_tree_is_empty(&tree, &mut context);
}

fn under_a_priority_mask_takes_spilled_joblets_of_the_served_priority_oldest_first<
    S: TestSettings,
>() {
    check_spilled_joblets_come_oldest_first::<S>(|tree, context| {
        tree.try_remove_masked(context, HIGH_AND_LOW_MASK, TestTree::<S>::ALL_SUBTREES_MASK)
    });
}

fn under_a_steal_mask_serves_only_the_subtrees_of_the_mask<S: TestSettings>() {
    const NUM_WAITING: u32 = 4;
    const STEAL_MASK: u64 = 1 << 2;
    const FIRST_INSIDE: u32 = NUM_STREAM + NUM_WAITING;

    let work = Work::new(&[(NUM_STREAM, HIGH), (NUM_WAITING, LOW), (NUM_WAITING, LOW)]);
    let tree = TestTree::<S>::new(3).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    let mut outside_context = TestContext::with_subtree(&tree, 1);
    let mut inside_context = TestContext::with_subtree(&tree, 2);

    work.add(&tree, &mut context, 0..NUM_STREAM);
    work.add(&tree, &mut outside_context, NUM_STREAM..FIRST_INSIDE);
    work.add(&tree, &mut inside_context, FIRST_INSIDE..work.len());

    // Once subtree 2 has no low work left, the starved removals fall back to the stream.
    let served = run_stream(&tree, &mut context, &work, 10 * TEST_PERIOD, |context| {
        tree.try_remove_masked(context, TestTree::<S>::ALL_PRIORITIES_MASK, STEAL_MASK)
    });
    assert_served(&served, &work, TEST_PERIOD, [LOW; NUM_WAITING as usize]);
    assert!(served.iter().all(|&(_, index)| index >= FIRST_INSIDE));

    assert_eq!(
        drain_and_count(&tree, &mut context),
        NUM_STREAM + NUM_WAITING
    );

    outside_context.flush();
    inside_context.flush();
    assert_tree_is_empty(&tree, &mut context);
}
