// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! A render thread and a pool of workers that sleep between frames.
//!
//! Every frame, the render thread adds a batch of high priority jobs and a few low priority ones, wakes the workers,
//! and runs jobs itself until the frame is done. It shows:
//!
//! * **Removals are best effort.** `None` means that this call found nothing while other threads work on the tree, not
//!   that the tree is empty. Workers try a few more times before they sleep.
//! * **Sleeping is up to you.** The tree has no threads and no locks. Here, a generation behind a mutex counts the
//!   batches, so that a worker on its way to sleep notices the one that was just added.
//! * **Priorities are strict.** The background jobs run when no frame job waits.
//!
//! Jobs that add more jobs need a wake on every add: see `event_count_workers` for a cheaper way.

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
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

use joblet::{Joblet, Priority, ThreadContext, Tree};

type WorkTree = Tree<4>;
type WorkContext<'tree> = ThreadContext<'tree, 4>;

const NUM_FRAMES: u32 = 60;
const NUM_FRAME_JOBS: u32 = 64;
const NUM_BACKGROUND_JOBS_PER_FRAME: u32 = 4;

/// The misses in a row before a worker sleeps. A few more tries are much cheaper than a sleep that comes too early.
const NUM_MISSES_BEFORE_SLEEP: u32 = 32;

enum JobKind {
    /// The render thread waits for it, and adds it again in the next frame.
    Frame,
    /// Runs once, whenever there is time.
    Background,
}

/// A unit of work.
///
/// The joblet is the first field of a `repr(C)` struct, so a pointer to it is a pointer to the job. The alignment
/// keeps two jobs off the same cache line, because different threads write to them.
///
/// Threads share jobs by reference, so what changes is atomic. Relaxed is enough for that: the add and the removal
/// of a job already order everything before the one ahead of everything after the other.
#[repr(C, align(128))]
struct Job {
    joblet: Joblet,
    kind: JobKind,
    input: AtomicU32,
    output: AtomicU32,
}

impl Job {
    const fn new(kind: JobKind, input: u32) -> Self {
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

/// What the workers sleep on.
struct SleepState {
    /// Counts the batches. A worker compares it with the last value it saw, so it cannot miss one.
    work_generation: u64,
    is_running: bool,
}

struct WorkerPool<'tree> {
    tree: &'tree WorkTree,

    sleep_state: Mutex<SleepState>,
    condition: Condvar,

    /// The jobs left in this frame.
    num_outstanding: AtomicU32,

    num_frame_jobs_run: AtomicU64,
    num_background_jobs_run: AtomicU64,
}

impl WorkerPool<'_> {
    /// Removes a job and runs it. Returns false on a miss.
    fn run_one(&self, context: &mut WorkContext<'_>) -> bool {
        let Some(joblet) = self.tree.try_remove(context) else {
            return false;
        };

        // SAFETY: this tree only gets the pointers of `Job::joblet`, from jobs that outlive every thread that removes.
        // Jobs are only ever shared, so a reference is fine even if somebody else still has one.
        let job = unsafe { joblet.cast::<Job>().as_ref() };

        job.output.store(
            compute(job.input.load(Ordering::Relaxed)),
            Ordering::Relaxed,
        );

        match job.kind {
            JobKind::Frame => {
                self.num_frame_jobs_run.fetch_add(1, Ordering::Relaxed);

                // Last: at zero, the render thread adds this job again. Release, so that it sees the job done.
                self.num_outstanding.fetch_sub(1, Ordering::Release);
            }
            JobKind::Background => {
                self.num_background_jobs_run.fetch_add(1, Ordering::Relaxed);
            }
        }

        true
    }

    fn run_worker(&self, mut context: WorkContext<'_>) {
        let mut last_work_generation = 0;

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

            // A batch that came after the last miss also raised the generation, so this returns at once.
            let state = self
                .condition
                .wait_while(self.sleep_state.lock().unwrap(), |state| {
                    state.is_running && state.work_generation == last_work_generation
                })
                .unwrap();

            if !state.is_running {
                break;
            }

            last_work_generation = state.work_generation;
        }

        // The context goes away here and hands its free entries back to the tree.
    }

    /// Changes what the workers sleep on and wakes them all.
    ///
    /// The change is made under the mutex: a worker holds it from its check until it sleeps, so the notification
    /// cannot fall in between.
    fn wake_all(&self, change: impl FnOnce(&mut SleepState)) {
        change(&mut self.sleep_state.lock().unwrap());
        self.condition.notify_all();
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
    let frame_jobs: Vec<_> = (0..NUM_FRAME_JOBS)
        .map(|index| Job::new(JobKind::Frame, index))
        .collect();
    let background_jobs: Vec<_> = (0..NUM_FRAMES * NUM_BACKGROUND_JOBS_PER_FRAME)
        .map(|index| Job::new(JobKind::Background, index))
        .collect();
    let frame_joblets: Vec<_> = frame_jobs.iter().map(Job::joblet).collect();

    // One subtree per thread, so that each works on memory of its own and does not get in the way of the others. Each
    // gets its own by index, whatever the order in which the threads start.
    let num_threads = num_threads();
    let num_workers = num_threads - 1;
    let tree = WorkTree::new(num_threads).expect("no memory for the tree");
    let mut render_context = WorkContext::with_subtree(&tree, num_workers);

    let pool = WorkerPool {
        tree: &tree,
        sleep_state: Mutex::new(SleepState {
            work_generation: 0,
            is_running: true,
        }),
        condition: Condvar::new(),
        num_outstanding: AtomicU32::new(0),
        num_frame_jobs_run: AtomicU64::new(0),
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
            pool.num_outstanding
                .store(NUM_FRAME_JOBS, Ordering::Relaxed);

            // A batch takes a run of entries at once, with far fewer atomic operations than one add per job. The jobs
            // of one priority come back in no particular order.
            //
            // SAFETY: the jobs outlive the tree and stay where they are. The last frame is done, so its jobs are out of
            // the tree. The priority is below 4.
            unsafe { tree.add_batch(&mut render_context, &frame_joblets, Priority::High.into()) };

            // One at a time, at a lower priority.
            for job in background_jobs {
                // SAFETY: as above, and every background job is added once.
                unsafe { tree.add(&mut render_context, job.joblet(), Priority::Low.into()) };
            }

            // After all the adds of the frame: a worker that is about to sleep sees the new generation, and looks
            // again.
            pool.wake_all(|state| state.work_generation += 1);

            // Help out rather than wait. Acquire pairs with the release of the last job.
            while pool.num_outstanding.load(Ordering::Acquire) != 0 {
                pool.run_one(&mut render_context);
            }
        }

        // The scope waits for the workers to end. The background jobs that they leave run below.
        pool.wake_all(|state| state.is_running = false);
    });

    let elapsed = begin.elapsed();
    let num_background_jobs_run_in_time = pool.num_background_jobs_run.load(Ordering::Relaxed);

    // The workers are gone and may have left background jobs. Without other threads, a miss means that nothing is left.
    while pool.run_one(&mut render_context) {}

    // The workers flushed their contexts when they ended. With this one, every free entry is back for the statistics.
    render_context.flush();

    let num_frame_jobs_run = pool.num_frame_jobs_run.load(Ordering::Relaxed);
    let num_background_jobs_run = pool.num_background_jobs_run.load(Ordering::Relaxed);
    let num_joblets_left = tree.stats().num_total_joblets;

    println!("{num_workers} workers and the render thread, {num_threads} subtrees");
    println!("{NUM_FRAMES} frames, {:?} per frame", elapsed / NUM_FRAMES);
    println!("{num_frame_jobs_run} frame jobs run");
    println!(
        "{num_background_jobs_run} background jobs run, {num_background_jobs_run_in_time} of them by the end of the \
         frames"
    );

    assert_eq!(
        num_frame_jobs_run,
        u64::from(NUM_FRAMES * NUM_FRAME_JOBS),
        "frame jobs run"
    );
    assert_eq!(
        num_background_jobs_run,
        background_jobs.len() as u64,
        "background jobs run"
    );
    assert_eq!(num_joblets_left, 0, "joblets left in the tree");
}
