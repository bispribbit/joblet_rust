//! Port of `tests/sources/test_joblet_tree_idle_wake.cpp`.
//!
//! With idle wakes, the tree keeps one bit per subtree without an awake worker, and every add returns them. The
//! policy is one awake worker per subtree, so a worker that leaves the scheduler has to hand its subtree over.
//!
//! Not ported:
//! * the calls with an unbound context, or with one of a tree that was destroyed and built again at the same address:
//!   a context always borrows a tree that is alive. The same calls with a context of another tree are tested instead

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
#![expect(
    unsafe_code,
    reason = "settings that turn the validation of contexts off"
)]

mod common;

use core::ptr::NonNull;
use core::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use core::time::Duration;
use std::time::Instant;

use common::{Joblets, NUM_PRIORITIES, TestContext, TestTree, add, add_batch, panics};
use joblet::{
    BoostContext, ContextValidation, IdleMask, IdleWake, IdleWakeMode, Joblet, NoIdleWake,
    Priority, SingleDomain, TreeSettings, tree_settings,
};
use parking_lot::{Condvar, Mutex};

trait IdleSettings:
    TreeSettings<Topology = SingleDomain, Handle = NonNull<Joblet>, IdleWake = IdleWake>
{
}

impl<S> IdleSettings for S where
    S: TreeSettings<Topology = SingleDomain, Handle = NonNull<Joblet>, IdleWake = IdleWake>
{
}

tree_settings! {
    struct Idle {
        type IdleWake = IdleWake;
    }
}
tree_settings! {
    struct IdleAllFlipped {
        type IdleWake = IdleWake;
        const FREE_ENTRY_RELEASE_CACHE: bool = false;
        const FREE_ENTRY_CACHE_BY_POINTER: bool = !Idle::FREE_ENTRY_CACHE_BY_POINTER;
        const DEFER_CACHED_LEAF_CLEAR: bool = false;
        const SPLIT_DRAIN: bool = false;
        const RELAXED_PRIORITY_WALK: bool = !Idle::RELAXED_PRIORITY_WALK;
        // SAFETY: the test that hands a tree the context of another one does not run with these settings.
        const CONTEXT_VALIDATION: ContextValidation = unsafe { ContextValidation::unchecked() };
    }
}

/// Runs `fn name<S: IdleSettings>()` with the default settings, and with all of them flipped.
macro_rules! idle_tests {
    ($($name:ident),* $(,)?) => {
        $(
            mod $name {
                #[test]
                fn defaults() {
                    super::$name::<super::Idle>();
                }

                #[test]
                fn all_flipped() {
                    super::$name::<super::IdleAllFlipped>();
                }
            }
        )*
    };
}

idle_tests! {
    wakes_no_second_worker_of_a_subtree_that_has_one_awake,
    a_worker_that_hands_its_subtree_over_before_it_waits_lets_the_pool_finish,
    strands_no_work_under_workers_parked_on_the_idle_mask,
    batch_add_returns_the_idle_mask_on_every_exit,
    batch_add_strands_no_work_under_workers_parked_on_the_idle_mask,
    claim_idle_worker_keeps_the_preferred_mask_across_retries,
    idle_mask_returns_waiting_subtrees_after_boost_n,
    boost_n_strands_no_work_under_workers_parked_on_the_idle_mask,
}

// Which adds end on a full barrier and return the idle mask.
const _: () = assert!(IdleWake::IS_ENABLED && !NoIdleWake::IS_ENABLED);

const NO_WORKER: IdleMask = IdleMask(0);
const ALL_SUBTREES: u64 = u64::MAX;

const HANG_TIMEOUT: Duration = Duration::from_secs(30);

/// Runs a closure at the end of a scope, also when the scope panics: the workers would wait for ever for a producer
/// that is gone.
struct OnDrop<F: Fn()>(F);

impl<F: Fn()> Drop for OnDrop<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

/// `SplitMix64`, in place of the Mersenne Twister of the C++ tests.
struct Random(u64);

impl Random {
    /// Returns a number from `start` to `end`, both included.
    const fn between(&mut self, start: u32, end: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

        start + ((mixed ^ (mixed >> 31)) % (end - start + 1) as u64) as u32
    }
}

/// Where workers sleep until an add claims their subtree.
///
/// A claim can come before its worker sleeps: it leaves a token, which the next worker of that subtree takes instead
/// of sleeping. One lock guards the sleepers and the tokens, so no wake falls in between.
struct IdleWait {
    state: Mutex<IdleWaitState>,
    /// One per worker.
    conditions: Box<[Condvar]>,
}

struct IdleWaitState {
    /// Per subtree.
    sleepers: Box<[Vec<usize>]>,
    /// Per subtree.
    num_tokens: Box<[u32]>,
    is_woken: Box<[bool]>,
    num_sleeping: usize,
    is_stopped: bool,
}

impl IdleWait {
    fn new(num_workers: usize, num_subtrees: u32) -> Self {
        Self {
            state: Mutex::new(IdleWaitState {
                sleepers: (0..num_subtrees).map(|_| Vec::new()).collect(),
                num_tokens: (0..num_subtrees).map(|_| 0).collect(),
                is_woken: vec![false; num_workers].into(),
                num_sleeping: 0,
                is_stopped: false,
            }),
            conditions: (0..num_workers).map(|_| Condvar::new()).collect(),
        }
    }

    /// Claims one subtree of the mask that an add returned, and wakes a worker there.
    fn wake_after_add<S: IdleSettings>(&self, tree: &TestTree<S>, idle_mask: IdleMask) {
        // There is nobody to claim when other producers were faster.
        if !idle_mask.is_empty()
            && let Some(subtree_index) = claim(tree, idle_mask)
        {
            self.wake_subtree(subtree_index);
        }
    }

    fn wake_subtree(&self, subtree_index: u32) {
        let mut state = self.state.lock();

        if let Some(worker_index) = state.sleepers[subtree_index as usize].pop() {
            state.num_sleeping -= 1;
            state.is_woken[worker_index] = true;
            self.conditions[worker_index].notify_one();
        } else {
            state.num_tokens[subtree_index as usize] += 1;
        }
    }

    /// Sleeps, unless there is a token to take. Returns false once the workers are stopped.
    ///
    /// The sleep has no timeout, which would paper over a lost wake-up. The producer has one, and stops the workers.
    fn commit_wait(&self, worker_index: usize, subtree_index: u32) -> bool {
        let mut state = self.state.lock();

        if state.is_stopped {
            return false;
        }

        let num_tokens = &mut state.num_tokens[subtree_index as usize];
        if *num_tokens != 0 {
            *num_tokens -= 1;
            return true;
        }

        state.is_woken[worker_index] = false;
        state.sleepers[subtree_index as usize].push(worker_index);
        state.num_sleeping += 1;

        self.conditions[worker_index].wait_while(&mut state, |state| {
            !state.is_woken[worker_index] && !state.is_stopped
        });

        !state.is_stopped
    }

    /// Returns true when every worker sleeps with no wake on its way. If nobody adds or boosts either, then nobody is
    /// left to find the work that is still in the tree.
    fn every_worker_sleeps(&self) -> bool {
        self.state.lock().num_sleeping == self.conditions.len()
    }

    fn stop(&self) {
        let mut state = self.state.lock();

        state.is_stopped = true;
        state.sleepers.iter_mut().for_each(Vec::clear);
        state.num_sleeping = 0;
        drop(state);

        for condition in &self.conditions {
            condition.notify_all();
        }
    }
}

/// Claims any subtree of the mask.
fn claim<S: IdleSettings>(tree: &TestTree<S>, idle_mask: IdleMask) -> Option<u32> {
    tree.claim_idle_worker(idle_mask, ALL_SUBTREES, ALL_SUBTREES)
}

/// Runs the joblets of the tree, and parks on the idle mask after a single miss, until `idle_wait` stops.
///
/// `has_hung` tells it that the test failed, for the case that it never goes to sleep.
fn run_worker<'tree, S: IdleSettings>(
    context: &mut TestContext<'tree, S>,
    idle_wait: &IdleWait,
    has_hung: &AtomicBool,
    worker_index: usize,
    dispatch: impl Fn(&mut TestContext<'tree, S>, NonNull<Joblet>),
) {
    let tree = context.tree();

    loop {
        if let Some(joblet) = tree.try_remove(context) {
            dispatch(context, joblet);
            continue;
        }

        if has_hung.load(Relaxed) {
            return;
        }

        tree.announce_idle(context);

        if let Some(joblet) = tree.try_remove(context) {
            // When an add claimed the bit already, it left a token, and the next park returns at once.
            tree.cancel_idle(context);
            dispatch(context, joblet);
            continue;
        }

        // Only reads, after the last removal is over: while that one cleared a stale bit, it could hide work from
        // another worker that just woke up, and this one is the one to look again.
        if tree.contains(TestTree::<S>::ALL_PRIORITIES_MASK) {
            tree.cancel_idle(context);
            continue;
        }

        if !idle_wait.commit_wait(worker_index, context.subtree_index()) {
            return;
        }

        // A claim cleared the bit, but a token or a handover did not.
        tree.cancel_idle(context);
    }
}

fn wakes_no_second_worker_of_a_subtree_that_has_one_awake<S: IdleSettings>() {
    let joblets = Joblets::new(3);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut first_context = TestContext::with_subtree(&tree, 0);
    let mut second_context = TestContext::with_subtree(&tree, 0);
    let mut producer_context = TestContext::with_subtree(&tree, 0);

    assert_eq!(
        add(&tree, &mut producer_context, joblets.get(0), 0),
        NO_WORKER
    );

    tree.announce_idle(&second_context);
    tree.announce_idle(&first_context);

    // The first worker finds work in its last look, and stays awake.
    assert_eq!(tree.try_remove(&mut first_context), Some(joblets.get(0)));
    assert!(tree.cancel_idle(&first_context));

    // So the second one can sleep on.
    assert_eq!(
        add(&tree, &mut producer_context, joblets.get(1), 0),
        NO_WORKER
    );
    assert_eq!(tree.try_remove(&mut first_context), Some(joblets.get(1)));

    // Now nobody is awake.
    tree.announce_idle(&first_context);

    let idle_mask = add(&tree, &mut producer_context, joblets.get(2), 0);
    assert_eq!(idle_mask, IdleMask(1));

    // One claim takes the subtree, and tells the worker that a wake is on its way.
    assert_eq!(claim(&tree, idle_mask), Some(0));
    assert_eq!(claim(&tree, idle_mask), None);
    assert!(!tree.cancel_idle(&second_context));

    assert_eq!(tree.try_remove(&mut second_context), Some(joblets.get(2)));
    assert_eq!(tree.stats().num_total_joblets, 0);
}

/// A parent adds a child and waits for it. Its worker is awake, so the add reports nobody to wake, although the other
/// worker of the subtree sleeps: without the handover, both would wait for ever.
fn a_worker_that_hands_its_subtree_over_before_it_waits_lets_the_pool_finish<S: IdleSettings>() {
    const NUM_WORKERS: usize = 2;
    const NUM_PARENTS: u32 = 200;

    // The child of a parent comes `NUM_PARENTS` after it.
    let joblets = Joblets::new(NUM_PARENTS * 2);
    let is_done: Vec<_> = (0..joblets.len()).map(|_| AtomicBool::new(false)).collect();

    let tree = TestTree::<S>::new(1).unwrap();
    let idle_wait = IdleWait::new(NUM_WORKERS, 1);

    let has_hung = AtomicBool::new(false);
    let num_parents_done = AtomicU32::new(0);

    // Gives up after `timeout`, or when another thread did.
    let wait_until_done = |index: u32, timeout| {
        let deadline = Instant::now() + timeout;

        while !is_done[index as usize].load(Acquire) && !has_hung.load(Relaxed) {
            if Instant::now() >= deadline {
                has_hung.store(true, Relaxed);
            }

            std::thread::yield_now();
        }
    };

    let dispatch = |context: &mut TestContext<'_, S>, joblet| {
        let index = joblets.index_of(joblet);

        if index < NUM_PARENTS {
            let child_index = index + NUM_PARENTS;
            let idle_mask = add(&tree, context, joblets.get(child_index), 0);
            idle_wait.wake_after_add(&tree, idle_mask);

            // The handover.
            idle_wait.wake_subtree(0);

            wait_until_done(child_index, HANG_TIMEOUT);
            num_parents_done.fetch_add(1, Release);
        }

        is_done[index as usize].store(true, Release);
    };

    std::thread::scope(|scope| {
        let _stop = OnDrop(|| idle_wait.stop());

        for worker_index in 0..NUM_WORKERS {
            let (tree, idle_wait, has_hung, dispatch) = (&tree, &idle_wait, &has_hung, &dispatch);

            scope.spawn(move || {
                let mut context = TestContext::with_subtree(tree, 0);
                run_worker(&mut context, idle_wait, has_hung, worker_index, dispatch);
            });
        }

        let mut context = TestContext::with_subtree(&tree, 0);

        for parent_index in 0..NUM_PARENTS {
            if has_hung.load(Relaxed) {
                break;
            }

            let idle_mask = add(&tree, &mut context, joblets.get(parent_index), 0);
            idle_wait.wake_after_add(&tree, idle_mask);

            // For the case that nobody wakes up to run the parent.
            wait_until_done(parent_index, HANG_TIMEOUT * 2);
        }
    });

    // Empty the tree before the checks: it panics when it is dropped with work in it.
    let mut context = TestContext::with_subtree(&tree, 0);
    while tree.try_remove(&mut context).is_some() {}

    assert!(!has_hung.into_inner(), "a job waited for ever");
    assert_eq!(num_parents_done.into_inner(), NUM_PARENTS);
}

struct Job {
    /// How many generations of descendants it adds when it runs.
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
    Stranded { num_jobs: u32 },
    /// Nothing got done for [`HANG_TIMEOUT`], with at least one worker awake.
    Hung,
}

const NUM_STRESS_SUBTREES: u32 = 4;

/// The tree, the workers and the jobs of a stress test.
///
/// Detecting stranded work takes no timeout. A worker adds the children of a job and wakes a worker for them before
/// it counts the job, so when every worker sleeps, with no wake on its way, a low count proves that the rest is in
/// the tree with nobody to find it. The timeout only catches workers that never sleep.
struct Pool<S: IdleSettings> {
    tree: TestTree<S>,
    idle_wait: IdleWait,
    has_hung: AtomicBool,
    num_dispatched: AtomicU32,
    // After the tree, which is dropped first.
    jobs: JobPool,
}

impl<S: IdleSettings> Pool<S> {
    fn new(num_workers: usize, num_jobs: u32) -> Self {
        Self {
            tree: TestTree::new(NUM_STRESS_SUBTREES).unwrap(),
            idle_wait: IdleWait::new(num_workers, NUM_STRESS_SUBTREES),
            has_hung: AtomicBool::new(false),
            num_dispatched: AtomicU32::new(0),
            jobs: JobPool::new(num_jobs),
        }
    }

    fn num_workers(&self) -> usize {
        self.idle_wait.conditions.len()
    }

    /// Adds a job, and wakes a worker for it.
    fn add(&self, context: &mut TestContext<'_, S>, num_generations: u32, priority: u32) {
        let joblet = self.jobs.take(num_generations, priority);
        let idle_mask = add(&self.tree, context, joblet, priority);
        self.idle_wait.wake_after_add(&self.tree, idle_mask);
    }

    /// Adds jobs at once, and wakes a worker for them.
    fn add_batch(
        &self,
        context: &mut TestContext<'_, S>,
        joblets: &[NonNull<Joblet>],
        priority: u32,
    ) {
        let idle_mask = add_batch(&self.tree, context, joblets, priority);
        self.idle_wait.wake_after_add(&self.tree, idle_mask);
    }

    /// The loop of a worker. With more than four of them, they share the subtrees.
    fn work<'pool>(
        &'pool self,
        worker_index: usize,
        run_job: impl Fn(&Self, &mut TestContext<'pool, S>, &Job),
    ) {
        let subtree_index = worker_index as u32 % NUM_STRESS_SUBTREES;
        let mut context = TestContext::with_subtree(&self.tree, subtree_index);

        run_worker(
            &mut context,
            &self.idle_wait,
            &self.has_hung,
            worker_index,
            |context, joblet| {
                run_job(self, context, self.jobs.job_of(joblet));

                // Last, see above.
                self.num_dispatched.fetch_add(1, Release);
            },
        );
    }

    /// Waits until `is_finished`, and fails when no job ran for [`HANG_TIMEOUT`], or as soon as `find_failure` finds something.
    fn wait(
        &self,
        yields: bool,
        is_finished: impl Fn() -> bool,
        find_failure: impl Fn() -> Option<Failure>,
    ) -> Result<(), Failure> {
        let mut deadline = Instant::now() + HANG_TIMEOUT;
        let mut num_seen = 0;
        let mut num_polls = 0_u32;

        while !is_finished() {
            if let Some(failure) = find_failure() {
                return Err(failure);
            }

            num_polls = num_polls.wrapping_add(1);
            if num_polls.is_multiple_of(1024) {
                let now = Instant::now();
                let num_done = self.num_dispatched.load(Relaxed);

                // Slow is fine: on a busy machine, the oversubscribed workers can take a while.
                if num_done != num_seen {
                    num_seen = num_done;
                    deadline = now + HANG_TIMEOUT;
                } else if now >= deadline {
                    self.has_hung.store(true, Relaxed);
                    return Err(Failure::Hung);
                }
            }

            if yields {
                std::thread::yield_now();
            }
        }

        Ok(())
    }

    /// Waits until this many jobs ran. `is_quiet` returns true when nobody is left to run another one.
    fn wait_for_jobs(
        &self,
        num_expected: u32,
        yields: bool,
        is_quiet: impl Fn() -> bool,
    ) -> Result<(), Failure> {
        let num_left = || num_expected - self.num_dispatched.load(Acquire);

        self.wait(
            yields,
            || num_left() == 0,
            || {
                // Read the count after the check: it cannot change any more.
                let num_jobs = if is_quiet() { num_left() } else { 0 };
                (num_jobs != 0).then_some(Failure::Stranded { num_jobs })
            },
        )
    }

    /// Checks the outcome and the tree once the workers are gone.
    fn finish(self, outcome: Result<(), (usize, Failure)>) {
        // Empty the tree before the checks: it panics when it is dropped with work in it.
        let mut context = TestContext::new(&self.tree);
        while self.tree.try_remove(&mut context).is_some() {}

        assert_eq!(
            outcome,
            Ok(()),
            "burst and failure with {} workers",
            self.num_workers()
        );
        assert_eq!(self.tree.stats().num_total_joblets, 0);
    }
}

/// One stress test at a time, as the C++ suite runs them: they would take the cores from each other, and the races
/// with few workers need every thread on a core of its own.
static STRESS_LOCK: Mutex<()> = Mutex::new(());

const MAX_SMALL_BURST: u32 = 8;

/// More than the tree holds, so that some of it spills.
const fn overflow_burst<S: IdleSettings>() -> u32 {
    NUM_STRESS_SUBTREES * TestTree::<S>::NUM_JOBLETS_PER_SUBTREE * 5 / 4
}

/// Runs bursts of jobs, each of which has to be done before the next one starts: every burst ends with all workers
/// about to sleep, where a miss that nobody owes strands work.
///
/// `add_burst` adds that many jobs, and each of them has two descendants, which `run_job` adds.
fn run_stress<S: IdleSettings>(
    num_bursts: usize,
    burst_size: impl Fn(usize, &mut Random) -> u32,
    add_burst: impl for<'pool> Fn(&'pool Pool<S>, &mut TestContext<'pool, S>, usize, u32),
    run_job: impl for<'pool> Fn(&Pool<S>, &mut TestContext<'pool, S>, &Job) + Sync,
) {
    const NUM_JOBS_PER_ADDED_JOB: u32 = 3;

    let _guard = STRESS_LOCK.lock();

    let num_oversubscribed =
        std::thread::available_parallelism().map_or(8, |num_threads| num_threads.get() * 2);

    for (seed, num_workers) in [1, 2, 3, 8, num_oversubscribed].into_iter().enumerate() {
        let mut random = Random(seed as u64);
        let bursts: Vec<_> = (0..num_bursts)
            .map(|burst_index| burst_size(burst_index, &mut random))
            .collect();

        let num_jobs = bursts.iter().sum::<u32>() * NUM_JOBS_PER_ADDED_JOB;
        let pool = Pool::<S>::new(num_workers, num_jobs);

        // Only with more threads than cores: otherwise the producer has to follow the end of a burst closely, to
        // catch the workers on their way to sleep.
        let yields = num_workers >= num_oversubscribed;

        let outcome = std::thread::scope(|scope| {
            let _stop = OnDrop(|| pool.idle_wait.stop());

            for worker_index in 0..num_workers {
                let (pool, run_job) = (&pool, &run_job);
                scope.spawn(move || pool.work(worker_index, run_job));
            }

            let mut context = TestContext::new(&pool.tree);
            let mut num_expected = 0;

            bursts
                .iter()
                .enumerate()
                .try_for_each(|(burst_index, &burst)| {
                    add_burst(&pool, &mut context, burst_index, burst);
                    num_expected += burst * NUM_JOBS_PER_ADDED_JOB;

                    pool.wait_for_jobs(num_expected, yields, || {
                        pool.idle_wait.every_worker_sleeps()
                    })
                    .map_err(|failure| (burst_index, failure))
                })
        });

        pool.finish(outcome);
    }
}

const fn next_priority(priority: u32) -> u32 {
    (priority + 1) % NUM_PRIORITIES as u32
}

fn strands_no_work_under_workers_parked_on_the_idle_mask<S: IdleSettings>() {
    run_stress::<S>(
        600,
        |burst_index, random| match burst_index % 300 {
            299 => overflow_burst::<S>(),
            _ => random.between(1, MAX_SMALL_BURST),
        },
        |pool, context, _, burst| {
            for index in 0..burst {
                pool.add(context, 2, index % NUM_PRIORITIES as u32);
            }
        },
        // A child, which has a child.
        |pool, context, job| {
            let num_generations = job.num_generations.load(Relaxed);

            if num_generations != 0 {
                let priority = next_priority(job.priority.load(Relaxed));
                pool.add(context, num_generations - 1, priority);
            }
        },
    );
}

fn batch_add_strands_no_work_under_workers_parked_on_the_idle_mask<S: IdleSettings>() {
    run_stress::<S>(
        300,
        |burst_index, random| match (burst_index % 150, burst_index % 30) {
            (149, _) => overflow_burst::<S>(),
            // More than a leaf.
            (_, 29) => S::NUM_JOBLETS_PER_LEAF_NODE + 32,
            _ => random.between(1, MAX_SMALL_BURST),
        },
        |pool, context, burst_index, burst| {
            let priority = burst_index as u32 % NUM_PRIORITIES as u32;
            let batch: Vec<_> = (0..burst).map(|_| pool.jobs.take(1, priority)).collect();

            pool.add_batch(context, &batch, priority);
        },
        // Two children at once.
        |pool, context, job| {
            if job.num_generations.load(Relaxed) != 0 {
                let priority = next_priority(job.priority.load(Relaxed));
                let children = [(); 2].map(|()| pool.jobs.take(0, priority));

                pool.add_batch(context, &children, priority);
            }
        },
    );
}

fn batch_add_returns_the_idle_mask_on_every_exit<S: IdleSettings>() {
    /// Adds a batch while the worker waits, and returns the mask of the add.
    fn add_while_idle<S: IdleSettings>(
        worker_context: &TestContext<'_, S>,
        producer_context: &mut TestContext<'_, S>,
        batch: &[NonNull<Joblet>],
    ) -> IdleMask {
        let tree = worker_context.tree();

        tree.announce_idle(worker_context);
        let idle_mask = add_batch(tree, producer_context, batch, 0);
        assert!(tree.cancel_idle(worker_context));

        idle_mask
    }

    fn drain<S: IdleSettings>(
        worker_context: &mut TestContext<'_, S>,
        producer_context: &mut TestContext<'_, S>,
    ) {
        while worker_context.tree().try_remove(worker_context).is_some() {}

        worker_context.flush();
        producer_context.flush();
    }

    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE as usize;

    let joblets = Joblets::new(num_resident as u32 + 16);
    let jobs: Vec<_> = (0..joblets.len()).map(|index| joblets.get(index)).collect();

    let tree = TestTree::<S>::new(1).unwrap();
    let mut worker = TestContext::with_subtree(&tree, 0);
    let mut producer = TestContext::with_subtree(&tree, 0);

    // An empty batch gives nobody a reason to wake up.
    assert_eq!(add_while_idle(&worker, &mut producer, &[]), NO_WORKER);

    // From the cache of the context, which the single add fills.
    assert_eq!(add(&tree, &mut producer, jobs[0], 0), NO_WORKER);
    assert_eq!(
        add_batch(&tree, &mut producer, &jobs[1..3], 0),
        NO_WORKER,
        "the worker is awake"
    );
    assert_eq!(
        add_while_idle(&worker, &mut producer, &jobs[3..5]),
        IdleMask(1)
    );
    drain(&mut worker, &mut producer);

    // From one leaf, with an empty cache.
    assert_eq!(
        add_while_idle(&worker, &mut producer, &jobs[..4]),
        IdleMask(1)
    );
    drain(&mut worker, &mut producer);

    // From more than one leaf.
    let num_jobs = S::NUM_JOBLETS_PER_LEAF_NODE as usize + 4;
    assert_eq!(
        add_while_idle(&worker, &mut producer, &jobs[..num_jobs]),
        IdleMask(1)
    );
    drain(&mut worker, &mut producer);

    // Into the last two entries, with four joblets that spill.
    let (first_jobs, last_jobs) = jobs.split_at(num_resident - 2);
    assert_eq!(add_batch(&tree, &mut producer, first_jobs, 0), NO_WORKER);
    producer.flush();
    assert_eq!(
        add_while_idle(&worker, &mut producer, &last_jobs[..6]),
        IdleMask(1)
    );

    // Into a full tree.
    assert_eq!(
        add_while_idle(&worker, &mut producer, &last_jobs[6..10]),
        IdleMask(1)
    );
    assert_eq!(tree.stats().num_spilled_joblets, 8);

    drain(&mut worker, &mut producer);
    assert_eq!(tree.stats().num_total_joblets, 0);
}

/// Only with the default settings: without the validation of contexts, a release build has no check to trip.
#[test]
fn idle_calls_reject_a_context_of_another_tree() {
    let joblets = Joblets::new(2);
    let tree = TestTree::<Idle>::new(1).unwrap();
    let other_tree = TestTree::<Idle>::new(1).unwrap();
    let mut other_context = TestContext::new(&other_tree);

    assert!(panics(|| {
        let batch = [joblets.get(0), joblets.get(1)];
        let _: IdleMask = add_batch(&tree, &mut other_context, &batch, 0);
    }));
    assert!(panics(|| tree.announce_idle(&other_context)));
    assert!(panics(|| {
        tree.cancel_idle(&other_context);
    }));

    assert_eq!(tree.idle_mask(), NO_WORKER);
    assert_eq!(tree.stats().num_total_joblets, 0);
}

fn claim_idle_worker_keeps_the_preferred_mask_across_retries<S: IdleSettings>() {
    const NEAR: u64 = 1 << 2 | 1 << 3;

    let joblets = Joblets::new(3);
    let tree = TestTree::<S>::new(4).unwrap();
    let mut workers = [0, 1, 2, 3].map(|index| TestContext::with_subtree(&tree, index));
    let mut producer = TestContext::with_subtree(&tree, 0);

    let announce = |workers: &[TestContext<'_, S>], indices: &[usize]| {
        for &index in indices {
            tree.announce_idle(&workers[index]);
        }
    };
    let claim_near = |idle_mask| tree.claim_idle_worker(idle_mask, NEAR, ALL_SUBTREES);

    // The preferred subtree 2 goes before subtree 0. The bit of a claimed subtree in `idle_mask` is stale after that:
    // the next claims find out, read the mask again, and still prefer subtree 3 to subtree 0.
    announce(&workers, &[0, 2, 3]);
    let idle_mask = add(&tree, &mut producer, joblets.get(0), 0);
    assert_eq!(idle_mask, IdleMask(1 << 0 | 1 << 2 | 1 << 3));

    for expected in [Some(2), Some(3), Some(0), None] {
        assert_eq!(claim_near(idle_mask), expected);
    }

    // A preferred worker goes idle after the add, and another claim takes the only preferred one of the mask: the
    // claim that reads the mask again finds the new one.
    announce(&workers, &[0, 2]);
    let idle_mask = add(&tree, &mut producer, joblets.get(1), 0);
    assert_eq!(idle_mask, IdleMask(1 << 0 | 1 << 2));

    assert_eq!(
        tree.claim_idle_worker(idle_mask, 1 << 2, ALL_SUBTREES),
        Some(2)
    );
    announce(&workers, &[3]);
    assert_eq!(claim_near(idle_mask), Some(3));

    // Without a preference, the lowest one.
    announce(&workers, &[1]);
    let idle_mask = add(&tree, &mut producer, joblets.get(2), 0);
    assert_eq!(idle_mask, IdleMask(1 << 0 | 1 << 1));
    assert_eq!(claim_near(NO_WORKER), None);

    for expected in [Some(0), Some(1), None] {
        assert_eq!(tree.claim_idle_worker(idle_mask, 0, ALL_SUBTREES), expected);
    }

    while tree.try_remove(&mut workers[0]).is_some() {}

    // Two classes of workers: a claim never takes a subtree of the other class, and leaves it idle.
    const CLASS_A: u64 = 1 << 0 | 1 << 2;
    const CLASS_B: u64 = 1 << 1 | 1 << 3;

    announce(&workers, &[0, 1, 2, 3]);
    let idle_mask = add(&tree, &mut producer, joblets.get(0), 0);
    assert_eq!(idle_mask, IdleMask(0b1111));

    for (preferred_mask, eligible_mask, expected) in [
        (1 << 3, CLASS_B, Some(3)),
        (1 << 3, CLASS_B, Some(1)),
        (1 << 3, CLASS_B, None),
        (ALL_SUBTREES, 0, None),
        (CLASS_A, CLASS_A, Some(0)),
        (CLASS_A, CLASS_A, Some(2)),
        (CLASS_A, CLASS_A, None),
    ] {
        assert_eq!(
            tree.claim_idle_worker(idle_mask, preferred_mask, eligible_mask),
            expected,
            "preferred {preferred_mask:#b}, eligible {eligible_mask:#b}"
        );
    }

    while tree.try_remove(&mut workers[0]).is_some() {}
    assert_eq!(tree.stats().num_total_joblets, 0);
}

fn idle_mask_returns_waiting_subtrees_after_boost_n<S: IdleSettings>() {
    let joblets = Joblets::new(2);
    let [high_job, low_job] = [joblets.get(0), joblets.get(1)];

    let tree = TestTree::<S>::new(2).unwrap();
    let mut first_worker = TestContext::with_subtree(&tree, 0);
    let second_worker = TestContext::with_subtree(&tree, 1);
    let mut producer = TestContext::with_subtree(&tree, 0);
    let mut boost_context = BoostContext::new(&tree);

    assert_eq!(tree.idle_mask(), NO_WORKER);

    for (joblet, priority) in [(high_job, Priority::High), (low_job, Priority::Low)] {
        assert_eq!(
            add(&tree, &mut producer, joblet, priority.into()),
            NO_WORKER
        );
    }

    tree.announce_idle(&first_worker);
    tree.announce_idle(&second_worker);

    assert_eq!(tree.boost_n(&mut boost_context, 1), 1);

    let idle_mask = tree.idle_mask();
    assert_eq!(idle_mask, IdleMask(1 << 0 | 1 << 1));

    assert_eq!(claim(&tree, idle_mask), Some(0));
    assert_eq!(tree.idle_mask(), IdleMask(1 << 1));

    assert!(tree.cancel_idle(&second_worker));
    assert_eq!(tree.idle_mask(), NO_WORKER);

    assert_eq!(tree.try_remove(&mut first_worker), Some(high_job));
    assert_eq!(tree.try_remove(&mut first_worker), Some(low_job));
    assert_eq!(tree.stats().num_total_joblets, 0);
}

fn boost_n_strands_no_work_under_workers_parked_on_the_idle_mask<S: IdleSettings>() {
    let _guard = STRESS_LOCK.lock();

    let num_boosted: u64 = [1, 2, 4, 8]
        .into_iter()
        .zip(100..)
        .map(|(num_workers, seed)| run_boost_stress::<S>(num_workers, seed))
        .sum();

    assert_ne!(num_boosted, 0);
}

/// Runs bursts of jobs next to a heartbeat thread, which boosts, and wakes a worker with
/// [`Tree::idle_mask`](joblet::Tree::idle_mask) whenever it raised work. Returns the number of boosted joblets.
///
/// The bursts that exceed the capacity of the tree have it boost resident and spilled joblets.
fn run_boost_stress<S: IdleSettings>(num_workers: usize, seed: u64) -> u64 {
    const NUM_SEED_JOBS: u32 = 32;
    const NUM_BURSTS: usize = 200;
    const OVERFLOW_BURST_PERIOD: usize = 100;

    let mut random = Random(seed);
    let bursts: Vec<_> = (1..=NUM_BURSTS)
        .map(|burst_number| {
            if burst_number.is_multiple_of(OVERFLOW_BURST_PERIOD) {
                overflow_burst::<S>()
            } else {
                random.between(2, 12)
            }
        })
        .collect();

    let pool = Pool::<S>::new(num_workers, NUM_SEED_JOBS + bursts.iter().sum::<u32>());

    let is_heartbeat_stopped = AtomicBool::new(false);
    // Odd while the heartbeat boosts or wakes a worker.
    let heartbeat_epoch = AtomicU64::new(0);
    let num_boosted = AtomicU64::new(0);

    let beat = || {
        let mut boost_context = BoostContext::new(&pool.tree);

        while !is_heartbeat_stopped.load(Relaxed) {
            heartbeat_epoch.fetch_add(1, Release);

            let num_raised = pool.tree.boost_n(&mut boost_context, 16);

            if num_raised != 0 {
                pool.idle_wait
                    .wake_after_add(&pool.tree, pool.tree.idle_mask());
                num_boosted.fetch_add(u64::from(num_raised), Release);
            }

            heartbeat_epoch.fetch_add(1, Release);
            std::thread::yield_now();
        }
    };

    // Every worker sleeps, and the heartbeat was not about to wake one of them.
    let is_quiet = || {
        let epoch = heartbeat_epoch.load(Acquire);

        epoch.is_multiple_of(2)
            && pool.idle_wait.every_worker_sleeps()
            && heartbeat_epoch.load(Acquire) == epoch
    };

    // High and low work: the low work starves, which is what a boost looks for.
    let priority_of = |index: u32| {
        u32::from(if index.is_multiple_of(2) {
            Priority::High
        } else {
            Priority::Low
        })
    };

    let outcome = std::thread::scope(|scope| {
        let _stop = OnDrop(|| {
            is_heartbeat_stopped.store(true, Release);
            pool.idle_wait.stop();
        });

        for worker_index in 0..num_workers {
            let pool = &pool;
            scope.spawn(move || pool.work(worker_index, |_, _, _| {}));
        }

        let mut context = TestContext::new(&pool.tree);

        // The workers of a small machine could finish every burst before the heartbeat gets to boost. So the first
        // jobs wait for it: all workers sleep, and only the heartbeat wakes one for them.
        pool.wait(true, || pool.idle_wait.every_worker_sleeps(), || None)
            .map_err(|failure| (0, failure))?;

        for index in 0..NUM_SEED_JOBS {
            let priority = priority_of(index);
            let joblet = pool.jobs.take(0, priority);
            let _: IdleMask = add(&pool.tree, &mut context, joblet, priority);
        }

        scope.spawn(beat);

        let mut num_expected = NUM_SEED_JOBS;

        pool.wait_for_jobs(num_expected, true, || {
            num_boosted.load(Acquire) != 0 && is_quiet()
        })
        .map_err(|failure| (0, failure))?;

        bursts
            .iter()
            .enumerate()
            .try_for_each(|(burst_index, &burst)| {
                for index in 0..burst {
                    pool.add(&mut context, 0, priority_of(index));
                }
                num_expected += burst;

                pool.wait_for_jobs(num_expected, true, is_quiet)
                    .map_err(|failure| (burst_index, failure))
            })
    });

    pool.finish(outcome);

    num_boosted.into_inner()
}
