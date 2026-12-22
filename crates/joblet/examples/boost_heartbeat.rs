// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! A heartbeat that keeps low priority work from starving, and a long job that steps aside.
//!
//! Priorities are strict: as long as high priority jobs wait, no worker takes a low priority one. This example runs
//! such a stream of jobs twice, first alone, when the low priority jobs do not move, and then with a thread that calls
//! [`Tree::boost_n`] on a timer.
//!
//! * A boost raises a joblet by one priority and leaves it in its subtree. It never raises into priority 0, whose
//!   latency stays protected.
//! * The heartbeat has a [`BoostContext`], which owns no subtree and never removes work.
//! * The period of the heartbeat and its budget decide how much low priority work gets done at least.
//! * A long job runs in slices. In between it asks [`Tree::contains_below`] whether more important work waits, and if
//!   so, adds itself again.

#![expect(
    unsafe_code,
    reason = "the tree holds pointers to jobs that it does not own"
)]

use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use core::time::Duration;
use std::time::Instant;

use joblet::{BoostContext, Joblet, Priority, ThreadContext, Tree};

type WorkTree = Tree<4>;
type WorkContext<'tree> = ThreadContext<'tree, 4>;

const NUM_BACKGROUND_JOBS: u32 = 32;
const NUM_LONG_JOB_SLICES: u32 = 8;
/// The background jobs and the long one.
const NUM_LOW_JOBS: u32 = NUM_BACKGROUND_JOBS + 1;

/// How long the stream runs without a heartbeat.
const STARVATION_TIME: Duration = Duration::from_millis(20);

/// A low priority job needs two boosts to get to the priority of the stream.
const HEARTBEAT_PERIOD: Duration = Duration::from_millis(1);
/// How many joblets of every priority a tick raises at most.
const NUM_BOOSTS_PER_TICK: u32 = 2;

/// The most that the main thread waits for one step of the run with a heartbeat.
const TIMEOUT: Duration = Duration::from_secs(5);

enum JobKind {
    /// A high priority job that adds itself again, which keeps the stream full until it stops.
    Stream,
    Background,
    /// Steps aside between two slices when more important work waits.
    Long {
        num_slices_left: AtomicU32,
    },
}

/// A unit of work, with its joblet first so that a pointer to one is a pointer to the other. The alignment keeps two
/// jobs off the same cache line, because different threads write to them.
///
/// Threads share jobs by reference, so what changes is atomic. Relaxed is enough for that: the add and the removal
/// of a job already order everything before the one ahead of everything after the other.
#[repr(C, align(128))]
struct Job {
    joblet: Joblet,
    kind: JobKind,
    /// A removal does not tell the priority, so a job that adds itself again has to know its own.
    priority: Priority,
    value: AtomicU32,
}

impl Job {
    const fn new(kind: JobKind, priority: Priority, value: u32) -> Self {
        Self {
            joblet: Joblet::new(),
            kind,
            priority,
            value: AtomicU32::new(value),
        }
    }

    /// Returns the pointer that the tree takes. It comes from the job, not from its joblet: a pointer made from the
    /// field could not be turned back into one to the job.
    fn joblet(&self) -> NonNull<Joblet> {
        NonNull::from(self).cast()
    }

    /// Stands in for real work.
    fn compute(&self) {
        let value = (0..256).fold(self.value.load(Ordering::Relaxed), |value, _| {
            value.wrapping_mul(1664525).wrapping_add(1013904223)
        });

        self.value.store(value, Ordering::Relaxed);
    }
}

struct WorkerPool<'tree> {
    tree: &'tree WorkTree,

    is_running: AtomicBool,
    is_stream_running: AtomicBool,

    num_streams_left: AtomicU32,
    num_low_jobs_left: AtomicU32,

    num_stream_jobs_run: AtomicU64,
    num_background_jobs_run: AtomicU32,
    num_long_job_slices_run: AtomicU32,
    num_long_job_yields: AtomicU32,
}

impl WorkerPool<'_> {
    fn add(&self, context: &mut WorkContext<'_>, job: &Job) {
        // SAFETY: the jobs of this example outlive the threads and the tree, and stay where they are. A job is in no
        // tree here: `main` adds each one once, and after that only the thread that removed a job adds it. The
        // priority is below 4.
        unsafe { self.tree.add(context, job.joblet(), job.priority.into()) };
    }

    fn run_worker(&self, mut context: WorkContext<'_>) {
        // The stream keeps every worker busy, so there is no point in sleeping. See `event_count_workers` for that.
        while self.is_running.load(Ordering::Relaxed) {
            if let Some(joblet) = self.tree.try_remove(&mut context) {
                // SAFETY: the tree only gets the pointers of `Job::joblet`, from jobs that outlive the threads. Jobs
                // are only ever shared, so a reference is fine even if somebody else still has one.
                let job = unsafe { joblet.cast::<Job>().as_ref() };

                self.run_job(&mut context, job);
            }
        }

        // The context goes away here and hands its free entries back to the tree, before `main` reads the statistics.
    }

    fn run_job(&self, context: &mut WorkContext<'_>, job: &Job) {
        match &job.kind {
            JobKind::Stream => {
                job.compute();
                self.num_stream_jobs_run.fetch_add(1, Ordering::Relaxed);

                if self.is_stream_running.load(Ordering::Relaxed) {
                    self.add(context, job);
                } else {
                    self.num_streams_left.fetch_sub(1, Ordering::Release);
                }
            }
            JobKind::Background => {
                job.compute();
                self.num_background_jobs_run.fetch_add(1, Ordering::Relaxed);
                self.num_low_jobs_left.fetch_sub(1, Ordering::Release);
            }
            JobKind::Long { num_slices_left } => self.run_long_job(context, job, num_slices_left),
        }
    }

    /// Runs the slices of a job, and steps aside between two of them when more important work waits.
    fn run_long_job(&self, context: &mut WorkContext<'_>, job: &Job, num_slices_left: &AtomicU32) {
        loop {
            job.compute();
            self.num_long_job_slices_run.fetch_add(1, Ordering::Relaxed);

            if num_slices_left.fetch_sub(1, Ordering::Relaxed) == 1 {
                self.num_low_jobs_left.fetch_sub(1, Ordering::Release);
                return;
            }

            // Against its own priority, even if a boost got it here. Cheap and best effort: this only reads the masks
            // of the root.
            if self.tree.contains_below(job.priority.into()) {
                self.num_long_job_yields.fetch_add(1, Ordering::Relaxed);

                // Another worker may run it from here on.
                self.add(context, job);
                return;
            }
        }
    }

    /// Raises work that waits until `is_running` is false. Returns the number of ticks and of raised joblets.
    fn run_heartbeat(&self, is_running: &AtomicBool) -> (u32, u64) {
        // Belongs to no subtree, and remembers where the last boost stopped so that the next one raises others.
        let mut context = BoostContext::new(self.tree);
        let mut num_ticks = 0;
        let mut num_boosted = 0;

        while is_running.load(Ordering::Relaxed) {
            // Only raises the priorities that more important work keeps waiting. If workers sleep, wake some when this
            // raised anything.
            num_boosted += u64::from(self.tree.boost_n(&mut context, NUM_BOOSTS_PER_TICK));
            num_ticks += 1;

            std::thread::sleep(HEARTBEAT_PERIOD);
        }

        (num_ticks, num_boosted)
    }
}

/// Waits until a counter is 0. Returns false after the timeout.
fn wait_for_zero(counter: &AtomicU32) -> bool {
    let begin = Instant::now();

    while counter.load(Ordering::Acquire) != 0 {
        if begin.elapsed() > TIMEOUT {
            return false;
        }

        std::thread::sleep(Duration::from_millis(1));
    }

    true
}

fn main() {
    // One subtree per worker. The main thread and the heartbeat need none.
    let num_cores =
        std::thread::available_parallelism().map_or(2, |num_cores| num_cores.get() as u32);
    let num_workers = num_cores.saturating_sub(1).clamp(1, 4);

    // Four stream jobs per worker are enough that some always wait. The jobs come before the tree, so that they are
    // still alive when it is gone.
    let num_streams = 4 * num_workers;
    let stream_jobs =
        (0..num_streams).map(|index| Job::new(JobKind::Stream, Priority::High, index));
    let background_jobs =
        (0..NUM_BACKGROUND_JOBS).map(|index| Job::new(JobKind::Background, Priority::Low, index));
    let long_job = Job::new(
        JobKind::Long {
            num_slices_left: AtomicU32::new(NUM_LONG_JOB_SLICES),
        },
        Priority::Low,
        0,
    );
    let jobs: Vec<_> = background_jobs
        .chain([long_job])
        .chain(stream_jobs)
        .collect();

    let tree = WorkTree::new(num_workers).expect("no memory for the tree");
    let mut contexts: Vec<_> = (0..num_workers)
        .map(|worker_index| WorkContext::with_subtree(&tree, worker_index))
        .collect();

    let pool = WorkerPool {
        tree: &tree,
        is_running: AtomicBool::new(true),
        is_stream_running: AtomicBool::new(true),
        num_streams_left: AtomicU32::new(num_streams),
        num_low_jobs_left: AtomicU32::new(NUM_LOW_JOBS),
        num_stream_jobs_run: AtomicU64::new(0),
        num_background_jobs_run: AtomicU32::new(0),
        num_long_job_slices_run: AtomicU32::new(0),
        num_long_job_yields: AtomicU32::new(0),
    };

    // A boosted job stays in its subtree. All of them start in the subtrees of the workers, next to the stream, so that
    // the workers find them there.
    for (index, job) in jobs.iter().enumerate() {
        let worker_index = index % contexts.len();

        if let Some(context) = contexts.get_mut(worker_index) {
            pool.add(context, job);
        }
    }

    let is_heartbeat_running = AtomicBool::new(true);

    std::thread::scope(|scope| {
        for context in contexts {
            let pool = &pool;
            scope.spawn(move || pool.run_worker(context));
        }

        // First, no heartbeat: the low priority jobs stay where they are.
        std::thread::sleep(STARVATION_TIME);

        let num_stream_jobs_run = pool.num_stream_jobs_run.load(Ordering::Relaxed);
        let num_low_jobs_starved = pool.num_low_jobs_left.load(Ordering::Acquire);

        // Then, with one, until all the low priority jobs are done.
        let begin = Instant::now();
        let heartbeat = scope.spawn(|| pool.run_heartbeat(&is_heartbeat_running));
        let is_low_work_done = wait_for_zero(&pool.num_low_jobs_left);
        let elapsed = begin.elapsed();

        // Stop in this order, so that every job gets to run: once the stream is over, nothing waits behind it. Check
        // the results when everything has stopped: a panic here would wait for threads that run forever.
        pool.is_stream_running.store(false, Ordering::Relaxed);
        let is_stream_done = wait_for_zero(&pool.num_streams_left);

        is_heartbeat_running.store(false, Ordering::Relaxed);
        let heartbeat = heartbeat.join();

        let is_all_done = wait_for_zero(&pool.num_low_jobs_left);
        pool.is_running.store(false, Ordering::Relaxed);

        let (num_ticks, num_boosted) = heartbeat.expect("the heartbeat panicked");

        println!("{num_workers} workers, {num_streams} jobs in the stream");
        println!(
            "without a heartbeat, in {STARVATION_TIME:?}: {num_stream_jobs_run} stream jobs run, \
             {num_low_jobs_starved} of {NUM_LOW_JOBS} low priority jobs left"
        );
        println!(
            "with a heartbeat: low priority jobs done in {elapsed:?}, {num_ticks} ticks, {num_boosted} joblets raised"
        );

        assert_eq!(
            num_low_jobs_starved, NUM_LOW_JOBS,
            "low priority jobs left without a heartbeat"
        );
        assert!(
            is_low_work_done,
            "the heartbeat did not get the low priority jobs done"
        );
        assert!(is_stream_done && is_all_done, "jobs got lost");
        assert_ne!(num_boosted, 0, "joblets raised");
    });

    let num_long_job_slices_run = pool.num_long_job_slices_run.load(Ordering::Relaxed);

    println!(
        "long job: {num_long_job_slices_run} slices, stepped aside {} times",
        pool.num_long_job_yields.load(Ordering::Relaxed)
    );
    println!(
        "{} stream jobs run in total",
        pool.num_stream_jobs_run.load(Ordering::Relaxed)
    );

    assert_eq!(
        pool.num_background_jobs_run.load(Ordering::Relaxed),
        NUM_BACKGROUND_JOBS,
        "background jobs run"
    );
    assert_eq!(num_long_job_slices_run, NUM_LONG_JOB_SLICES, "slices run");
    assert_eq!(
        tree.stats().num_total_joblets,
        0,
        "joblets left in the tree"
    );
}
