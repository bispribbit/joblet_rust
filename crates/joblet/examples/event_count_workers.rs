// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Workers that sleep on an event count, for jobs that add more jobs.
//!
//! The scenario of `render_thread_and_workers`, except that every frame job adds a follow-up job when it runs. So every
//! add has to look for a sleeping worker, and a mutex per add would cost too much. With the event count, an add
//! while everybody is awake pays one fence and one load.
//!
//! The event count is safe because a removal only misses a job while another call is moving it, or while another call
//! is about to look again. `docs/details/miss_and_parking_guarantee.md` in the C++ library has the proof.
//! `idle_wake_workers` does the same with the support of the tree.

#![expect(
    unsafe_code,
    reason = "the tree holds pointers to jobs that it does not own"
)]
#![expect(
    clippy::disallowed_types,
    clippy::unwrap_used,
    reason = "only the standard library, whose locks fail when a thread panics while it holds them"
)]

use core::ptr::NonNull;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

use joblet::{Joblet, Priority, ThreadContext, Tree};

type WorkTree = Tree<4>;
type WorkContext<'tree> = ThreadContext<'tree, 4>;

const NUM_FRAMES: u32 = 60;
const NUM_FRAME_JOBS: u32 = 64;
const NUM_BACKGROUND_JOBS_PER_FRAME: u32 = 4;

/// The misses in a row before a worker gets ready to sleep. A wake costs far more than a few more tries, which often
/// bridge the gap between two adds.
const NUM_MISSES_BEFORE_SLEEP: u32 = 32;

enum JobKind<'jobs> {
    /// Adds a follow-up job. The render thread waits for both, and uses them again in the next frame.
    Frame {
        follow_up: &'jobs Job<'jobs>,
    },
    FollowUp,
    /// Runs once, whenever there is time.
    Background,
}

/// A unit of work, with its joblet first so that a pointer to one is a pointer to the other. The alignment keeps two
/// jobs off the same cache line, because different threads write to them.
///
/// Threads share jobs by reference, so what changes is atomic. Relaxed is enough for that: the add and the removal
/// of a job already order everything before the one ahead of everything after the other.
#[repr(C, align(128))]
struct Job<'jobs> {
    joblet: Joblet,
    kind: JobKind<'jobs>,
    input: AtomicU32,
    output: AtomicU32,
}

impl<'jobs> Job<'jobs> {
    const fn new(kind: JobKind<'jobs>, input: u32) -> Self {
        Self {
            joblet: Joblet::new(),
            kind,
            input: AtomicU32::new(input),
            output: AtomicU32::new(0),
        }
    }

    /// Returns the pointer that the tree takes. It comes from the job, not from its joblet: a pointer made from the
    /// field could not be turned back into one to the job.
    fn joblet(&self) -> NonNull<Joblet> {
        NonNull::from(self).cast()
    }
}

/// Keeps a value that every add reads away from the ones that change more often.
#[repr(align(128))]
struct CacheLine<T>(T);

/// Lets workers sleep without losing a wake, at the price of a fence per add.
///
/// Both sides write, run a `SeqCst` fence, and then read what the other side writes:
///
/// | A producer            | A worker                  |
/// |-----------------------|---------------------------|
/// | adds a job            | counts itself as a waiter |
/// | fence                 | fence                     |
/// | reads the waiters     | tries one last removal    |
///
/// One of the two fences comes first, so at least one side sees the other: the producer finds the waiter and wakes
/// it, or the worker finds the job.
struct EventCount {
    /// False once the pool stops.
    is_running: Mutex<bool>,
    condition: Condvar,

    /// Counts the wakes. Only written under the mutex, but also read without it.
    generation: AtomicU64,

    /// The workers that sleep or are about to. On cache lines of its own, because every add reads it.
    num_waiters: CacheLine<AtomicU32>,
}

impl EventCount {
    const fn new() -> Self {
        Self {
            is_running: Mutex::new(true),
            condition: Condvar::new(),
            generation: AtomicU64::new(0),
            num_waiters: CacheLine(AtomicU32::new(0)),
        }
    }

    /// Wakes up to `num_added` workers. Call it after every add.
    ///
    /// A thread that calls `boost_n` needs it too, when that raised something.
    fn notify(&self, num_added: u32) {
        // Keeps the load below after the add. The add only releases its job, so without the fence the load could go
        // first, on x86-64 too: this thread would see no waiter while the last removal of the waiter sees no job.
        fence(Ordering::SeqCst);

        // Relaxed: the fence does the ordering.
        let num_waiters = self.num_waiters.0.load(Ordering::Relaxed);

        // The common case: everybody is awake, and the add needs no mutex.
        if num_waiters == 0 {
            return;
        }

        // The new generation turns back every worker that is on its way to sleep, not only the one that gets woken:
        // the last removal of such a worker may have hidden the job from the others for a moment. The mutex makes sure
        // that a worker sees it in its check, or sleeps already and gets the notification.
        {
            let _guard = self.is_running.lock().unwrap();
            self.generation.fetch_add(1, Ordering::Relaxed);
        }

        if num_added >= num_waiters {
            self.condition.notify_all();
        } else {
            for _ in 0..num_added {
                self.condition.notify_one();
            }
        }
    }

    /// Counts the caller as a waiter and returns the generation to sleep on.
    ///
    /// Next, try one last removal. Then call [`cancel_wait`](Self::cancel_wait) if it found a job, or
    /// [`commit_wait`](Self::commit_wait) if it missed.
    fn prepare_wait(&self) -> u64 {
        self.num_waiters.0.fetch_add(1, Ordering::SeqCst);

        // Before the fence, so before the last removal: a wake for a job that the removal misses comes later than this
        // load and changes the value.
        let generation = self.generation.load(Ordering::Relaxed);

        // Keeps the last removal after the count, the other half of the fence in `notify`. `SeqCst` on the count alone
        // does not do that on AArch64, where the loads of a removal can still move ahead of it.
        fence(Ordering::SeqCst);

        generation
    }

    /// Goes back to work.
    fn cancel_wait(&self) {
        // Relaxed: a producer that still counts this worker only wakes somebody for nothing.
        self.num_waiters.0.fetch_sub(1, Ordering::Relaxed);
    }

    /// Sleeps until a wake that came after `prepare_wait`. Returns false when the pool stops.
    fn commit_wait(&self, generation: u64) -> bool {
        let is_running = *self
            .condition
            .wait_while(self.is_running.lock().unwrap(), |is_running| {
                // Relaxed: the mutex orders it.
                *is_running && self.generation.load(Ordering::Relaxed) == generation
            })
            .unwrap();

        self.cancel_wait();
        is_running
    }

    fn stop(&self) {
        *self.is_running.lock().unwrap() = false;
        self.condition.notify_all();
    }
}

struct WorkerPool<'tree> {
    tree: &'tree WorkTree,
    event_count: EventCount,

    /// The frame jobs and follow-up jobs left in this frame.
    num_outstanding: AtomicU32,

    num_frame_jobs_run: AtomicU64,
    num_follow_up_jobs_run: AtomicU64,
    num_background_jobs_run: AtomicU64,
}

impl WorkerPool<'_> {
    /// Removes a job and runs it. Returns false on a miss.
    fn run_one(&self, context: &mut WorkContext<'_>) -> bool {
        let Some(joblet) = self.tree.try_remove(context) else {
            return false;
        };

        self.run_job(context, joblet);
        true
    }

    fn run_job(&self, context: &mut WorkContext<'_>, joblet: NonNull<Joblet>) {
        // SAFETY: `joblet` comes from this tree, which only gets the pointers of `Job::joblet`, from jobs that outlive
        // every thread that removes. Jobs are only ever shared, so a reference is fine even if somebody else still has
        // one.
        let job = unsafe { joblet.cast::<Job<'_>>().as_ref() };

        let output = compute(job.input.load(Ordering::Relaxed));
        job.output.store(output, Ordering::Relaxed);

        match job.kind {
            JobKind::Frame { follow_up } => {
                follow_up.input.store(output, Ordering::Relaxed);

                // SAFETY: the follow-up job outlives the tree and stays where it is. Only this frame job adds it, once
                // per frame, and a frame ends after the follow-up jobs have run. The priority is below 4.
                unsafe {
                    self.tree
                        .add(context, follow_up.joblet(), Priority::High.into());
                };
                self.event_count.notify(1);

                self.num_frame_jobs_run.fetch_add(1, Ordering::Relaxed);
                self.finish_frame_work();
            }
            JobKind::FollowUp => {
                self.num_follow_up_jobs_run.fetch_add(1, Ordering::Relaxed);
                self.finish_frame_work();
            }
            JobKind::Background => {
                self.num_background_jobs_run.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// The last step of a job: at zero, the render thread adds the jobs again. Release, so that it sees them done.
    fn finish_frame_work(&self) {
        self.num_outstanding.fetch_sub(1, Ordering::Release);
    }

    fn run_worker(&self, mut context: WorkContext<'_>) {
        loop {
            // Drain the tree. A miss does not mean that it is empty, so only several in a row count.
            let mut num_misses = 0;

            while num_misses < NUM_MISSES_BEFORE_SLEEP {
                num_misses = if self.run_one(&mut context) {
                    0
                } else {
                    num_misses + 1
                };
            }

            let generation = self.event_count.prepare_wait();

            // The last removal. It has to come after `prepare_wait`: the misses above prove nothing.
            if let Some(joblet) = self.tree.try_remove(&mut context) {
                // Before the job, so that adds do not look for a sleeper while it runs.
                self.event_count.cancel_wait();
                self.run_job(&mut context, joblet);
            } else if !self.event_count.commit_wait(generation) {
                break;
            }
        }

        // The context goes away here and hands its free entries back to the tree.
    }
}

/// Stands in for real work.
fn compute(value: u32) -> u32 {
    (0..256).fold(value, |value, _| {
        value.wrapping_mul(1664525).wrapping_add(1013904223)
    })
}

/// Returns one thread per core, the calling one included, and at least one worker.
fn num_threads() -> u32 {
    let num_cores =
        std::thread::available_parallelism().map_or(2, |num_cores| num_cores.get() as u32);

    num_cores.clamp(2, WorkTree::MAX_SUBTREES)
}

fn main() {
    // The jobs come first, so that they are still alive when the tree and the threads are gone.
    let follow_up_jobs: Vec<_> = (0..NUM_FRAME_JOBS)
        .map(|_| Job::new(JobKind::FollowUp, 0))
        .collect();
    let frame_jobs: Vec<_> = (0..)
        .zip(&follow_up_jobs)
        .map(|(index, follow_up)| Job::new(JobKind::Frame { follow_up }, index))
        .collect();
    let background_jobs: Vec<_> = (0..NUM_FRAMES * NUM_BACKGROUND_JOBS_PER_FRAME)
        .map(|index| Job::new(JobKind::Background, index))
        .collect();
    let frame_joblets: Vec<_> = frame_jobs.iter().map(Job::joblet).collect();

    // One subtree per thread. The plain `try_remove` looks at all of them, so the event count is safe with any number.
    let num_threads = num_threads();
    let num_workers = num_threads - 1;
    let tree = WorkTree::new(num_threads).expect("no memory for the tree");
    let mut render_context = WorkContext::with_subtree(&tree, num_workers);

    let pool = WorkerPool {
        tree: &tree,
        event_count: EventCount::new(),
        num_outstanding: AtomicU32::new(0),
        num_frame_jobs_run: AtomicU64::new(0),
        num_follow_up_jobs_run: AtomicU64::new(0),
        num_background_jobs_run: AtomicU64::new(0),
    };

    let begin = Instant::now();

    std::thread::scope(|scope| {
        for worker_index in 0..num_workers {
            let context = WorkContext::with_subtree(&tree, worker_index);
            let pool = &pool;
            scope.spawn(move || pool.run_worker(context));
        }

        for background_jobs in background_jobs.chunks(NUM_BACKGROUND_JOBS_PER_FRAME as usize) {
            // Every frame job and its follow-up job.
            pool.num_outstanding
                .store(NUM_FRAME_JOBS * 2, Ordering::Relaxed);

            // SAFETY: the jobs outlive the tree and stay where they are. The last frame is done, so its jobs are out of
            // the tree. The priority is below 4.
            unsafe { tree.add_batch(&mut render_context, &frame_joblets, Priority::High.into()) };
            // Up to one worker per job of the batch.
            pool.event_count.notify(NUM_FRAME_JOBS);

            for job in background_jobs {
                // SAFETY: as above, and every background job is added once.
                unsafe { tree.add(&mut render_context, job.joblet(), Priority::Low.into()) };
                pool.event_count.notify(1);
            }

            // Help out rather than wait. Acquire pairs with the release of the last job.
            while pool.num_outstanding.load(Ordering::Acquire) != 0 {
                pool.run_one(&mut render_context);
            }
        }

        // The scope waits for the workers to end. The background jobs that they leave run below.
        pool.event_count.stop();
    });

    let elapsed = begin.elapsed();
    let num_background_jobs_run_in_time = pool.num_background_jobs_run.load(Ordering::Relaxed);

    // The workers are gone and may have left background jobs. Without other threads, a miss means that nothing is left.
    while pool.run_one(&mut render_context) {}

    // The workers flushed their contexts when they ended. With this one, every free entry is back for the statistics.
    render_context.flush();

    let num_frame_jobs_run = pool.num_frame_jobs_run.load(Ordering::Relaxed);
    let num_follow_up_jobs_run = pool.num_follow_up_jobs_run.load(Ordering::Relaxed);
    let num_background_jobs_run = pool.num_background_jobs_run.load(Ordering::Relaxed);
    let num_joblets_left = tree.stats().num_total_joblets;

    println!("{num_workers} workers and the render thread, {num_threads} subtrees");
    println!("{NUM_FRAMES} frames, {:?} per frame", elapsed / NUM_FRAMES);
    println!("{num_frame_jobs_run} frame jobs and {num_follow_up_jobs_run} follow-up jobs run");
    println!(
        "{num_background_jobs_run} background jobs run, {num_background_jobs_run_in_time} of them by the end of the \
         frames"
    );

    let num_expected = u64::from(NUM_FRAMES * NUM_FRAME_JOBS);
    assert_eq!(num_frame_jobs_run, num_expected, "frame jobs run");
    assert_eq!(num_follow_up_jobs_run, num_expected, "follow-up jobs run");
    assert_eq!(
        num_background_jobs_run,
        background_jobs.len() as u64,
        "background jobs run"
    );
    assert_eq!(num_joblets_left, 0, "joblets left in the tree");
}
