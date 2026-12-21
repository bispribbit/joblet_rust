//! Port of `tests/sources/test_joblet_tree_concurrency.cpp`.
//!
//! Every test case is ported. "tree add/add multi threaded" and "tree add/add+remove multi threaded" have the same
//! body in C++, so one test here runs the iterations of both.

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

use core::ptr::NonNull;
use core::sync::atomic::{AtomicU32, Ordering};
use core::time::Duration;
use std::time::Instant;

use common::{
    Joblets, NUM_PRIORITIES, NUM_TEST_JOBLETS, NUM_TEST_JOBLETS_PER_PRIORITY, TestContext,
    TestSettings, TestTree, add, variant_tests,
};
use joblet::{Joblet, Priority};

variant_tests! {
    two_threads_add_then_one_removes,
    two_threads_add_then_two_remove,
    one_thread_adds_while_another_removes,
    saturates_every_core,
    oversubscribes_every_core,
    strands_no_work_under_oversubscription,
}

/// How often the tests with two threads run, for more schedules.
const NUM_ITERATIONS: u32 = 100;

/// A miss does not prove that the tree is empty while others work on it, so a worker only gives up after this many in
/// a row. It does give up, so that a lost joblet fails the test instead of hanging it.
const NUM_MISSES_BEFORE_GIVING_UP: u32 = 1024;

/// Counts the removals of every joblet, from any thread.
///
/// Workers record what they see and the test checks it after they are done: a panic in one worker would leave the
/// others waiting for its joblets forever.
struct Tally<'joblets> {
    joblets: &'joblets Joblets,
    num_times_removed: Vec<AtomicU32>,
    num_removed: AtomicU32,
    num_unknown: AtomicU32,
}

impl<'joblets> Tally<'joblets> {
    fn new(joblets: &'joblets Joblets) -> Self {
        Self {
            joblets,
            num_times_removed: (0..joblets.len()).map(|_| AtomicU32::new(0)).collect(),
            num_removed: AtomicU32::new(0),
            num_unknown: AtomicU32::new(0),
        }
    }

    fn record(&self, joblet: NonNull<Joblet>) {
        let first = self.joblets.get(0).addr().get();
        let index = joblet.addr().get().wrapping_sub(first) / size_of::<Joblet>();

        self.num_times_removed
            .get(index)
            .unwrap_or(&self.num_unknown)
            .fetch_add(1, Ordering::Relaxed);
        self.num_removed.fetch_add(1, Ordering::Release);
    }

    fn num_removed(&self) -> u32 {
        self.num_removed.load(Ordering::Acquire)
    }

    /// Checks that every joblet was removed once.
    fn assert_complete(&self) {
        let num_wrong = self
            .num_times_removed
            .iter()
            .filter(|count| count.load(Ordering::Relaxed) != 1)
            .count();

        assert_eq!(
            self.num_unknown.load(Ordering::Relaxed),
            0,
            "unknown joblets"
        );
        assert_eq!(num_wrong, 0, "joblets lost or removed twice");
        assert_eq!(self.num_removed(), self.joblets.len(), "removed joblets");
    }
}

fn assert_num_joblets_per_priority<S: TestSettings>(tree: &TestTree<S>, num_joblets: u32) {
    let stats = tree.stats();

    assert_eq!(stats.num_subtrees, 2);
    assert_eq!(stats.num_total_joblets, NUM_PRIORITIES as u32 * num_joblets);
    assert_eq!(stats.num_joblets, [num_joblets; NUM_PRIORITIES]);
}

/// Adds a range of joblets, with the priorities in turn.
fn add_mixed<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
    first_index: u32,
    num_joblets: u32,
) {
    for index in 0..num_joblets {
        let joblet = joblets.get(first_index + index);
        add(tree, context, joblet, index % NUM_PRIORITIES as u32);
    }
}

/// Fills an empty tree from the calling thread and another one.
fn add_from_two_threads<S: TestSettings>(
    tree: &TestTree<S>,
    main_context: &mut TestContext<'_, S>,
    joblets: &Joblets,
) {
    assert_num_joblets_per_priority(tree, 0);

    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut context = TestContext::new(tree);
            add_mixed(tree, &mut context, joblets, 0, NUM_TEST_JOBLETS);
        });

        add_mixed(
            tree,
            main_context,
            joblets,
            NUM_TEST_JOBLETS,
            NUM_TEST_JOBLETS,
        );
    });

    assert_num_joblets_per_priority(tree, NUM_TEST_JOBLETS_PER_PRIORITY * 2);
}

fn remove_until_misses<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    tally: &Tally<'_>,
) {
    let mut num_misses = 0;

    while num_misses < NUM_MISSES_BEFORE_GIVING_UP {
        if let Some(joblet) = tree.try_remove(context) {
            tally.record(joblet);
            num_misses = 0;
        } else {
            num_misses += 1;
        }
    }
}

fn two_threads_add_then_one_removes<S: TestSettings>() {
    for _ in 0..NUM_ITERATIONS * 2 {
        let joblets = Joblets::new(NUM_TEST_JOBLETS * 2);
        let tree = TestTree::<S>::new(2).unwrap();
        let mut context = TestContext::new(&tree);

        add_from_two_threads(&tree, &mut context, &joblets);

        // The first miss ends the drain: nobody else works on the tree.
        let tally = Tally::new(&joblets);

        while let Some(joblet) = tree.try_remove(&mut context) {
            tally.record(joblet);
        }

        tally.assert_complete();
        assert_num_joblets_per_priority(&tree, 0);
    }
}

fn two_threads_add_then_two_remove<S: TestSettings>() {
    for _ in 0..NUM_ITERATIONS {
        let joblets = Joblets::new(NUM_TEST_JOBLETS * 2);
        let tree = TestTree::<S>::new(2).unwrap();
        let mut main_context = TestContext::new(&tree);

        add_from_two_threads(&tree, &mut main_context, &joblets);

        let tally = Tally::new(&joblets);

        std::thread::scope(|scope| {
            scope.spawn(|| remove_until_misses(&tree, &mut TestContext::new(&tree), &tally));
            remove_until_misses(&tree, &mut main_context, &tally);
        });

        tally.assert_complete();
        assert_num_joblets_per_priority(&tree, 0);
    }
}

fn one_thread_adds_while_another_removes<S: TestSettings>() {
    for _ in 0..NUM_ITERATIONS {
        let joblets = Joblets::new(NUM_TEST_JOBLETS);
        let tree = TestTree::<S>::new(2).unwrap();
        let mut main_context = TestContext::new(&tree);

        assert_num_joblets_per_priority(&tree, 0);

        let tally = Tally::new(&joblets);

        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut context = TestContext::new(&tree);
                add_mixed(&tree, &mut context, &joblets, 0, NUM_TEST_JOBLETS);
            });

            // A time limit rather than a number of misses, which can run out before the other thread starts.
            let deadline = Instant::now() + Duration::from_secs(30);

            while tally.num_removed() < NUM_TEST_JOBLETS && Instant::now() < deadline {
                // Reading the clock costs as much as a miss, so do it rarely.
                for _ in 0..1024 {
                    if let Some(joblet) = tree.try_remove(&mut main_context) {
                        tally.record(joblet);
                    }
                }
            }
        });

        tally.assert_complete();
        assert_num_joblets_per_priority(&tree, 0);
    }
}

fn num_cores() -> u32 {
    std::thread::available_parallelism().map_or(4, |num_cores| num_cores.get() as u32)
}

fn saturates_every_core<S: TestSettings>() {
    let num_threads = num_cores().min(TestTree::<S>::MAX_SUBTREES);
    let num_per_thread = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    for _ in 0..10 {
        let joblets = Joblets::new(num_threads * num_per_thread);
        let tree = TestTree::<S>::new(num_threads).unwrap();
        let mut main_context = TestContext::new(&tree);

        assert_eq!(tree.stats().num_subtrees, num_threads);

        // Contexts bind round robin: made one after the other here, each gets a subtree of its own to fill.
        let mut contexts: Vec<_> = (0..num_threads).map(|_| TestContext::new(&tree)).collect();

        // The threads only share the root masks.
        std::thread::scope(|scope| {
            for (thread_index, context) in (0..).zip(&mut contexts) {
                let (tree, joblets) = (&tree, &joblets);
                let first_index = thread_index * num_per_thread;

                scope.spawn(move || add_mixed(tree, context, joblets, first_index, num_per_thread));
            }
        });

        assert_eq!(tree.stats().num_total_joblets, joblets.len());

        // Each thread drains its own subtree first, then steals from the others.
        let tally = Tally::new(&joblets);

        std::thread::scope(|scope| {
            for context in &mut contexts {
                scope.spawn(|| remove_until_misses(&tree, context, &tally));
            }
        });

        // Collect what the workers gave up on.
        while let Some(joblet) = tree.try_remove(&mut main_context) {
            tally.record(joblet);
        }

        tally.assert_complete();
        assert_eq!(tree.stats().num_total_joblets, 0);
    }
}

fn oversubscribes_every_core<S: TestSettings>() {
    // Half again as many threads as cores, so that the scheduler stops some in the middle of an operation.
    let num_subtrees = num_cores().min(TestTree::<S>::MAX_SUBTREES);
    let num_threads = num_subtrees + num_subtrees.div_ceil(2);
    assert!(num_threads > num_subtrees);

    // Some subtrees get two threads. Half a subtree each, so that they do not spill even if every removal misses.
    let num_per_subtree = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_per_thread = num_per_subtree / 2;

    for _ in 0..10 {
        let joblets = Joblets::new(num_threads * num_per_thread);
        let refill = Joblets::new(num_subtrees * num_per_subtree);
        let tree = TestTree::<S>::new(num_subtrees).unwrap();
        let mut main_context = TestContext::new(&tree);

        assert_eq!(tree.stats().num_subtrees, num_subtrees);

        let tally = Tally::new(&joblets);

        let run_worker = |first_index| {
            let mut context = TestContext::new(&tree);

            for index in 0..num_per_thread {
                let joblet = joblets.get(first_index + index);
                add(&tree, &mut context, joblet, index % NUM_PRIORITIES as u32);

                if let Some(joblet) = tree.try_remove(&mut context) {
                    tally.record(joblet);
                }
            }
        };

        std::thread::scope(|scope| {
            for thread_index in 0..num_threads {
                let run_worker = &run_worker;
                scope.spawn(move || run_worker(thread_index * num_per_thread));
            }
        });

        while let Some(joblet) = tree.try_remove(&mut main_context) {
            tally.record(joblet);
        }

        tally.assert_complete();
        assert_eq!(tree.stats().num_total_joblets, 0);

        // The tally does not see an entry that got lost or that two threads got: fill every subtree to find out.
        // The contexts of these threads bind to one subtree each, in some order.
        main_context.flush();

        std::thread::scope(|scope| {
            for subtree_index in 0..num_subtrees {
                let (tree, refill) = (&tree, &refill);

                scope.spawn(move || {
                    let mut context = TestContext::new(tree);

                    for index in 0..num_per_subtree {
                        let joblet = refill.get(subtree_index * num_per_subtree + index);
                        add(tree, &mut context, joblet, Priority::Normal.into());
                    }
                });
            }
        });

        assert_eq!(tree.stats().num_total_joblets, refill.len());

        while tree.try_remove(&mut main_context).is_some() {}

        assert_eq!(tree.stats().num_total_joblets, 0);
    }
}

/// Guards the clear of a work mask that races with another clear: a restore that only loads the root bit can leave the
/// bit of a subtree set under a cleared root bit, which hides the work from the root scan.
///
/// Such work stays in the tree after a drain from one context, when no other thread runs. It takes more threads than
/// subtrees, and several priorities, so that a leaf runs out of one priority while it holds another.
fn strands_no_work_under_oversubscription<S: TestSettings>() {
    const NUM_SUBTREES: u32 = 4;
    const NUM_ADDS_PER_THREAD: u32 = 8192;
    // The C++ library measured these counts against the broken code: measure again before lowering the release one. A
    // debug build takes more than ten seconds for all of them.
    const NUM_ITERATIONS: u32 = if cfg!(debug_assertions) { 10 } else { 50 };

    let num_threads = num_cores() * 2;

    for iteration in 0..NUM_ITERATIONS {
        let joblets = Joblets::new(num_threads * NUM_ADDS_PER_THREAD);
        let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
        let mut main_context = TestContext::new(&tree);

        std::thread::scope(|scope| {
            for thread_index in 0..num_threads {
                let (tree, joblets) = (&tree, &joblets);

                scope.spawn(move || {
                    let mut context = TestContext::new(tree);

                    for index in 0..NUM_ADDS_PER_THREAD {
                        let joblet = joblets.get(thread_index * NUM_ADDS_PER_THREAD + index);
                        add(tree, &mut context, joblet, index % NUM_PRIORITIES as u32);

                        // Misses let the population grow.
                        tree.try_remove(&mut context);
                    }
                });
            }
        });

        while tree.try_remove(&mut main_context).is_some() {}

        let num_stranded = tree.stats().num_total_joblets;

        // A context finds the work of its home subtree without the root. Drain before the check, or the tree would
        // panic a second time when it is dropped.
        if num_stranded != 0 {
            for subtree_index in 0..NUM_SUBTREES {
                let mut context = TestContext::with_subtree(&tree, subtree_index);
                while tree.try_remove(&mut context).is_some() {}
            }
        }

        assert_eq!(num_stranded, 0, "stranded joblets in iteration {iteration}");
        assert_eq!(tree.stats().num_total_joblets, 0);
    }
}
