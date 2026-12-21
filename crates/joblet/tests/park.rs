//! Port of `tests/sources/test_joblet_tree_park.cpp`.
//!
//! A removal is best effort: it can miss work while another call is in flight. Workers that park on an event count are
//! still safe as long as every miss overlaps a call of a thread that is awake, and looks again. A miss that nobody
//! owes would leave work in the tree until the next add. These tests look for such a miss.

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
use core::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
    fence,
};
use core::time::Duration;
use std::time::Instant;

use common::{
    Joblets, NUM_PRIORITIES, TestContext, TestSettings, TestTree, add, flushed_stats, variant_tests,
};
use joblet::{Joblet, Priority};
use parking_lot::{Condvar, Mutex};

variant_tests! {
    misses_no_work_when_no_other_call_runs,
    strands_no_work_under_parked_workers,
    masked_removal_clears_the_stale_bits_of_its_subtree_and_then_steals,
    masked_removal_misses_no_work_when_retried,
    strands_no_work_under_parked_foreground_and_background_workers,
}

const REALTIME: u32 = Priority::Realtime as u32;
const HIGH: u32 = Priority::High as u32;

/// The priorities that a foreground worker takes. The others are left to the background workers, which take any.
const FOREGROUND_MASK: u32 = 1 << REALTIME | 1 << HIGH;

/// A masked removal clears one stale bit per priority of its mask at most before it looks at the other subtrees.
const MAX_MASKED_ATTEMPTS: u32 = FOREGROUND_MASK.count_ones() + 1;

/// Tries as often as a foreground worker must before it may sleep.
///
/// This spells [`Tree::try_remove_final`](joblet::Tree::try_remove_final) out, as the C++ test does.
fn remove_foreground<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
) -> Option<NonNull<Joblet>> {
    (0..MAX_MASKED_ATTEMPTS).find_map(|_| remove_foreground_once(tree, context))
}

fn remove_foreground_once<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
) -> Option<NonNull<Joblet>> {
    tree.try_remove_masked(context, FOREGROUND_MASK, TestTree::<S>::ALL_SUBTREES_MASK)
}

/// `SplitMix64`, in place of the Mersenne Twister of the C++ tests.
struct Random(u64);

impl Random {
    /// Returns a number below `end`.
    const fn below(&mut self, end: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

        ((mixed ^ (mixed >> 31)) % end as u64) as u32
    }
}

/// Adds and removes at random on one thread, through nine contexts that share four subtrees and so trip over the
/// stale bits of each other. With no other call in flight, a removal has no excuse to miss.
///
/// The population goes up and down in waves, across empty, the size of a leaf, and more than the tree holds, which
/// spills. With `mixes_masked_removals`, half of the removals only take foreground work.
fn check_waves<S: TestSettings>(
    seed: u64,
    num_steps: u32,
    max_medium_wave: u32,
    mixes_masked_removals: bool,
) {
    const NUM_SUBTREES: u32 = 4;
    const NUM_CONTEXTS: u32 = 9;

    let capacity = NUM_SUBTREES * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(capacity + capacity / 4);
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
    let mut contexts: Vec<_> = (0..NUM_CONTEXTS)
        .map(|index| TestContext::with_subtree(&tree, index))
        .collect();

    // A joblet is either in this list or in the tree, so the counts are exact.
    let mut free_joblets: Vec<_> = (0..joblets.len()).collect();
    let mut priorities = vec![0; joblets.len() as usize];
    let mut num_in_tree = [0_u32; NUM_PRIORITIES];

    let mut random = Random(seed);
    let mut num_missed = 0;
    let mut first_missed_step = None;
    let mut num_outside_mask = 0;

    let mut is_filling = true;
    let mut target = 1;

    for step in 0..num_steps {
        let num_total: u32 = num_in_tree.iter().sum();

        if num_total >= target {
            is_filling = false;
        } else if num_total == 0 {
            is_filling = true;
            target = match random.below(8) {
                0 => joblets.len(),
                1..4 => 1 + random.below(64),
                _ => 1 + random.below(max_medium_wave),
            };
        }

        let context = &mut contexts[random.below(NUM_CONTEXTS) as usize];

        // Three adds for every removal on the way up, and the reverse on the way down.
        if (random.below(4) != 0) == is_filling
            && let Some(index) = free_joblets.pop()
        {
            let priority = random.below(NUM_PRIORITIES as u32);

            add(&tree, context, joblets.get(index), priority);
            priorities[index as usize] = priority;
            num_in_tree[priority as usize] += 1;
            continue;
        }

        let is_masked = mixes_masked_removals && random.below(2) == 0;

        let (removed, num_eligible) = if is_masked {
            (
                remove_foreground(&tree, context),
                num_in_tree[REALTIME as usize] + num_in_tree[HIGH as usize],
            )
        } else {
            (tree.try_remove(context), num_total)
        };

        if let Some(joblet) = removed {
            let index = joblets.index_of(joblet);
            let priority = priorities[index as usize];

            num_outside_mask += u32::from(is_masked && FOREGROUND_MASK >> priority & 1 == 0);
            num_in_tree[priority as usize] -= 1;
            free_joblets.push(index);
        } else if num_eligible != 0 {
            num_missed += 1;
            first_missed_step.get_or_insert(step);
        }
    }

    // Empty the tree before the checks: it panics when it is dropped with work in it.
    let mut num_left: u32 = num_in_tree.iter().sum();
    let mut removed_any = true;

    while num_left != 0 && removed_any {
        removed_any = false;

        for context in &mut contexts {
            while tree.try_remove(context).is_some() {
                num_left -= 1;
                removed_any = true;
            }
        }
    }

    assert_eq!(num_missed, 0, "first miss at step {first_missed_step:?}");
    assert_eq!(num_outside_mask, 0);
    assert_eq!(num_left, 0);
}

fn misses_no_work_when_no_other_call_runs<S: TestSettings>() {
    check_waves::<S>(1, 400_000, 2048, false);
}

fn masked_removal_misses_no_work_when_retried<S: TestSettings>() {
    check_waves::<S>(7, 50_000, 1024, true);
}

fn masked_removal_clears_the_stale_bits_of_its_subtree_and_then_steals<S: TestSettings>() {
    let joblets = Joblets::new(3);
    let tree = TestTree::<S>::new(2).unwrap();
    let mut context = TestContext::with_subtree(&tree, 0);
    // Wraps around to subtree 0 as well, and starts at another leaf.
    let mut alias_context = TestContext::with_subtree(&tree, 2);
    let mut remote_context = TestContext::with_subtree(&tree, 1);

    // Each of the two contexts leaves a stale bit at a priority of its own.
    for (context, index, priority) in [(&mut context, 0, REALTIME), (&mut alias_context, 1, HIGH)] {
        add(&tree, context, joblets.get(index), priority);
        assert_eq!(
            tree.try_remove_masked(context, 1 << priority, TestTree::<S>::ALL_SUBTREES_MASK),
            Some(joblets.get(index))
        );
    }

    let remote_job = joblets.get(2);
    add(&tree, &mut remote_context, remote_job, HIGH);

    let mut num_misses = 0;
    let found = (0..MAX_MASKED_ATTEMPTS).find_map(|_| {
        remove_foreground_once(&tree, &mut context).or_else(|| {
            num_misses += 1;
            None
        })
    });

    assert_eq!(found, Some(remote_job));
    assert_eq!(num_misses, if S::DEFER_CACHED_LEAF_CLEAR { 2 } else { 0 });

    let stats = flushed_stats(
        &tree,
        &mut [&mut context, &mut alias_context, &mut remote_context],
    );
    assert_eq!(stats.num_total_joblets, 0);
}

/// Which work a worker takes, and in which list of the event count it sleeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// Takes the priorities of [`FOREGROUND_MASK`].
    Foreground,
    /// Takes every priority.
    Background,
}

/// An event count with a list of the sleepers rather than one shared condition variable: a worker on a list has no
/// wake on its way, which is what lets the tests tell stranded work from slow workers.
///
/// Both classes share one generation, so that an add makes every worker that is about to sleep look again, whatever
/// its class. The lists are apart, so that an add of background work wakes a worker that can take it. The C++ tests
/// have a second event count for a single class: it is this one with background workers only.
struct EventCount {
    state: Mutex<EventCountState>,
    /// One per worker.
    conditions: Box<[Condvar]>,
    /// Written under the lock, read without it by `prepare_wait`.
    generation: AtomicU64,
    num_waiters: AtomicU32,
}

struct EventCountState {
    foreground_sleepers: Vec<usize>,
    background_sleepers: Vec<usize>,
    is_woken: Box<[bool]>,
    is_stopped: bool,
}

impl EventCount {
    fn new(num_workers: usize) -> Self {
        Self {
            state: Mutex::new(EventCountState {
                foreground_sleepers: Vec::with_capacity(num_workers),
                background_sleepers: Vec::with_capacity(num_workers),
                is_woken: vec![false; num_workers].into(),
                is_stopped: false,
            }),
            conditions: (0..num_workers).map(|_| Condvar::new()).collect(),
            generation: AtomicU64::new(0),
            num_waiters: AtomicU32::new(0),
        }
    }

    /// Wakes a worker that can take the work that an add just published at `priority`. Call it after every add.
    fn notify_after_add(&self, priority: u32) {
        // Between the publish of the add and the load of the count, against the fence in `prepare_wait`: either this
        // thread sees the waiter, or the last probe of the waiter sees the work.
        fence(SeqCst);

        if self.num_waiters.load(Relaxed) == 0 {
            return;
        }

        let mut state = self.state.lock();
        self.generation
            .store(self.generation.load(Relaxed) + 1, Relaxed);

        let is_foreground_work = FOREGROUND_MASK >> priority & 1 != 0;
        let sleeper = if is_foreground_work && !state.foreground_sleepers.is_empty() {
            state.foreground_sleepers.pop()
        } else {
            state.background_sleepers.pop()
        };

        if let Some(worker_index) = sleeper {
            self.wake(&mut state, worker_index);
        }
    }

    /// Announces that the caller is about to sleep, and returns the ticket for [`commit_wait`](Self::commit_wait).
    ///
    /// The caller has to look for work once more. If it finds some, it calls [`cancel_wait`](Self::cancel_wait).
    fn prepare_wait(&self) -> u64 {
        self.num_waiters.fetch_add(1, SeqCst);
        let seen_generation = self.generation.load(Relaxed);

        // Keeps the loads of the last probe behind the increment. On AArch64 they are `ldapr`, which can pass an
        // earlier release store.
        fence(SeqCst);

        seen_generation
    }

    fn cancel_wait(&self) {
        self.num_waiters.fetch_sub(1, Relaxed);
    }

    /// Sleeps, unless an add came after `prepare_wait`. Returns false once the event count is stopped.
    ///
    /// The sleep has no timeout, which would paper over a lost wake-up. The producer has one, and stops the workers.
    fn commit_wait(&self, worker_index: usize, class: Class, seen_generation: u64) -> bool {
        let is_running = {
            let mut state = self.state.lock();

            if !state.is_stopped && self.generation.load(Relaxed) == seen_generation {
                state.is_woken[worker_index] = false;

                match class {
                    Class::Foreground => state.foreground_sleepers.push(worker_index),
                    Class::Background => state.background_sleepers.push(worker_index),
                }

                self.conditions[worker_index]
                    .wait_while(&mut state, |state| !state.is_woken[worker_index]);
            }

            !state.is_stopped
        };

        self.num_waiters.fetch_sub(1, Relaxed);

        is_running
    }

    /// Returns true when every worker sleeps with no wake on its way. If the producer adds nothing either, then
    /// nobody is left to find the work that is still in the tree.
    fn every_worker_sleeps(&self) -> bool {
        let state = self.state.lock();
        state.foreground_sleepers.len() + state.background_sleepers.len() == self.conditions.len()
    }

    fn stop(&self) {
        let mut state = self.state.lock();
        state.is_stopped = true;

        while let Some(worker_index) = state
            .foreground_sleepers
            .pop()
            .or_else(|| state.background_sleepers.pop())
        {
            self.wake(&mut state, worker_index);
        }
    }

    fn wake(&self, state: &mut EventCountState, worker_index: usize) {
        state.is_woken[worker_index] = true;
        self.conditions[worker_index].notify_one();
    }
}

/// Stops the workers when the producer is done, also when it panics: the scope would wait for them for ever.
struct StopOnDrop<'a>(&'a EventCount);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.stop();
    }
}

struct Job {
    /// How many descendants it has: a job of generation 2 adds one of generation 1 when it runs.
    num_generations: AtomicU32,
    priority: AtomicU32,
}

/// The jobs of a run, each used once, so that none is reused while the tree still holds it.
struct JobPool {
    joblets: Joblets,
    jobs: Box<[Job]>,
    num_used: AtomicU32,
}

impl JobPool {
    fn new(num_jobs: u32) -> Self {
        Self {
            joblets: Joblets::new(num_jobs),
            jobs: (0..num_jobs)
                .map(|_| Job {
                    num_generations: AtomicU32::new(0),
                    priority: AtomicU32::new(0),
                })
                .collect(),
            num_used: AtomicU32::new(0),
        }
    }

    /// Takes a new job out of the pool. The add that follows publishes its fields.
    fn take(&self, num_generations: u32, priority: u32) -> NonNull<Joblet> {
        let index = self.num_used.fetch_add(1, Relaxed);
        let job = &self.jobs[index as usize];

        job.num_generations.store(num_generations, Relaxed);
        job.priority.store(priority, Relaxed);

        self.joblets.get(index)
    }

    fn job_of(&self, joblet: NonNull<Joblet>) -> &Job {
        &self.jobs[self.joblets.index_of(joblet) as usize]
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Failure {
    /// Every worker sleeps, and this many jobs never ran.
    Stranded { burst_index: usize, num_jobs: u32 },
    /// Nothing got done for [`HANG_TIMEOUT`], with at least one worker awake.
    Hung { burst_index: usize },
}

const HANG_TIMEOUT: Duration = Duration::from_secs(30);

/// Release builds run the bursts of the C++ tests. Debug builds run a third, which still overflow the tree twice.
const DEBUG_DIVISOR: usize = if cfg!(debug_assertions) { 3 } else { 1 };

/// The descendants of every job of a burst.
const NUM_GENERATIONS: u32 = 2;

struct Stress {
    seed: u64,
    num_workers: usize,
    /// The first workers are the foreground ones, the others the background ones.
    num_foreground_workers: usize,
    /// Whether worker `n` lives on subtree `n` (modulo their number), rather than on the next one round robin.
    binds_by_index: bool,
    num_bursts: usize,
    /// One burst in this many exceeds the capacity of the tree, which spills.
    overflow_burst_period: usize,
    /// Yields between two looks at the workers. Only with more threads than cores: otherwise the producer has to
    /// follow the end of a burst closely, to catch the workers on their way to sleep.
    yields: bool,
}

/// Runs bursts of jobs, each of which has to be done before the next one starts: every burst ends with all workers
/// about to sleep, where a miss that nobody owes strands work. A job adds its child to the subtree of its worker, so
/// that adds race with the removals there.
///
/// Detecting stranded work takes no timeout. A worker adds its child and notifies before it counts its job, so when
/// every worker sleeps, with no wake on its way, a low count proves that the rest is in the tree with nobody to find
/// it. The timeout only catches workers that never sleep.
///
/// No heartbeat takes part: a thread that boosts would have to notify as well.
fn run_stress<S: TestSettings>(stress: &Stress) {
    const NUM_SUBTREES: u32 = 4;
    const MAX_SMALL_BURST: u32 = 8;

    let overflow_burst = NUM_SUBTREES * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE * 5 / 4;

    let mut random = Random(stress.seed);
    let bursts: Vec<_> = (1..=stress.num_bursts)
        .map(|burst_number| {
            if burst_number.is_multiple_of(stress.overflow_burst_period) {
                overflow_burst
            } else {
                1 + random.below(MAX_SMALL_BURST)
            }
        })
        .collect();

    let pool = JobPool::new(bursts.iter().sum::<u32>() * (NUM_GENERATIONS + 1));
    let tree = TestTree::<S>::new(NUM_SUBTREES).unwrap();
    let event_count = EventCount::new(stress.num_workers);

    let num_dispatched = AtomicU32::new(0);
    let num_outside_mask = AtomicU32::new(0);
    // Tells the workers that the test failed, for one that would never go to sleep.
    let has_hung = AtomicBool::new(false);

    let add_job = |context: &mut TestContext<'_, S>, num_generations, priority| {
        let joblet = pool.take(num_generations, priority);
        add(&tree, context, joblet, priority);
        event_count.notify_after_add(priority);
    };

    let dispatch = |context: &mut TestContext<'_, S>, joblet, class| {
        let job = pool.job_of(joblet);
        let num_generations = job.num_generations.load(Relaxed);
        let priority = job.priority.load(Relaxed);

        if class == Class::Foreground && FOREGROUND_MASK >> priority & 1 == 0 {
            num_outside_mask.fetch_add(1, Relaxed);
        }

        if num_generations != 0 {
            let child_priority = (priority + 1) % NUM_PRIORITIES as u32;
            add_job(context, num_generations - 1, child_priority);
        }

        // Last, see above.
        num_dispatched.fetch_add(1, Release);
    };

    let work = |worker_index: usize| {
        let class = if worker_index < stress.num_foreground_workers {
            Class::Foreground
        } else {
            Class::Background
        };
        let mut context = if stress.binds_by_index {
            TestContext::with_subtree(&tree, worker_index as u32)
        } else {
            TestContext::new(&tree)
        };

        loop {
            // One miss is enough to park, so that every miss puts the protocol to the test.
            let joblet = match class {
                Class::Foreground => remove_foreground_once(&tree, &mut context),
                Class::Background => tree.try_remove(&mut context),
            };

            if let Some(joblet) = joblet {
                dispatch(&mut context, joblet, class);
                continue;
            }

            if has_hung.load(Relaxed) {
                break;
            }

            let seen_generation = event_count.prepare_wait();

            let joblet = match class {
                Class::Foreground => remove_foreground(&tree, &mut context),
                Class::Background => tree.try_remove(&mut context),
            };

            if let Some(joblet) = joblet {
                event_count.cancel_wait();
                dispatch(&mut context, joblet, class);
                continue;
            }

            if !event_count.commit_wait(worker_index, class, seen_generation) {
                break;
            }
        }
    };

    let wait_for_burst = |burst_index, num_expected| {
        let mut deadline = Instant::now() + HANG_TIMEOUT;
        let mut num_seen = 0;
        let mut num_polls = 0_u32;

        while num_dispatched.load(Acquire) != num_expected {
            if event_count.every_worker_sleeps() {
                // Read the count again: it cannot change any more now that all of them sleep.
                let num_jobs = num_expected - num_dispatched.load(Acquire);

                if num_jobs != 0 {
                    return Err(Failure::Stranded {
                        burst_index,
                        num_jobs,
                    });
                }
            }

            num_polls = num_polls.wrapping_add(1);
            if num_polls.is_multiple_of(1024) {
                let now = Instant::now();
                let num_done = num_dispatched.load(Relaxed);

                // Slow is fine: on a busy machine, the oversubscribed workers can take a while.
                if num_done != num_seen {
                    num_seen = num_done;
                    deadline = now + HANG_TIMEOUT;
                } else if now >= deadline {
                    has_hung.store(true, Relaxed);
                    return Err(Failure::Hung { burst_index });
                }
            }

            if stress.yields {
                std::thread::yield_now();
            }
        }

        Ok(())
    };

    let outcome = std::thread::scope(|scope| {
        let _stop = StopOnDrop(&event_count);

        for worker_index in 0..stress.num_workers {
            let work = &work;
            scope.spawn(move || work(worker_index));
        }

        let mut context = if stress.binds_by_index {
            TestContext::with_subtree(&tree, 0)
        } else {
            TestContext::new(&tree)
        };
        let mut num_expected = 0;

        bursts
            .iter()
            .enumerate()
            .try_for_each(|(burst_index, &burst)| {
                for index in 0..burst {
                    add_job(&mut context, NUM_GENERATIONS, index % NUM_PRIORITIES as u32);
                }

                num_expected += burst * (NUM_GENERATIONS + 1);
                wait_for_burst(burst_index, num_expected)
            })
    });

    // Empty the tree before the checks: it panics when it is dropped with work in it.
    let mut context = TestContext::new(&tree);
    while tree.try_remove(&mut context).is_some() {}

    assert_eq!(outcome, Ok(()), "with {} workers", stress.num_workers);
    assert_eq!(tree.stats().num_total_joblets, 0);
    assert_eq!(num_outside_mask.into_inner(), 0);
}

/// One stress test at a time, as the C++ suite runs them: the variants would take the cores from each other, and the
/// races with few workers need every thread on a core of its own.
static STRESS_LOCK: Mutex<()> = Mutex::new(());

fn num_oversubscribed_workers() -> usize {
    std::thread::available_parallelism().map_or(8, |num_threads| num_threads.get() * 2)
}

fn strands_no_work_under_parked_workers<S: TestSettings>() {
    let _guard = STRESS_LOCK.lock();

    // One to three workers are the critical counts: a large pool nearly always has another one that finds the work.
    // More threads than cores share subtrees, and are preempted in the middle of a call.
    let worker_counts = [1, 2, 3, num_oversubscribed_workers()];

    for (seed, num_workers) in worker_counts.into_iter().enumerate() {
        run_stress::<S>(&Stress {
            seed: seed as u64,
            num_workers,
            num_foreground_workers: 0,
            binds_by_index: false,
            num_bursts: 600 / DEBUG_DIVISOR,
            overflow_burst_period: 300 / DEBUG_DIVISOR,
            yields: num_workers >= num_oversubscribed_workers(),
        });
    }
}

fn strands_no_work_under_parked_foreground_and_background_workers<S: TestSettings>() {
    let _guard = STRESS_LOCK.lock();

    // Each worker on its own subtree, and then subtrees that both classes share.
    let num_oversubscribed = num_oversubscribed_workers().max(8);

    for (seed, num_workers) in [(100, 4), (101, num_oversubscribed)] {
        run_stress::<S>(&Stress {
            seed,
            num_workers,
            num_foreground_workers: num_workers / 2,
            binds_by_index: true,
            num_bursts: 300 / DEBUG_DIVISOR,
            overflow_burst_period: 150 / DEBUG_DIVISOR,
            yields: num_workers >= num_oversubscribed,
        });
    }
}
