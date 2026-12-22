// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Workers that sleep with the help of the tree, which knows what subtrees are idle.
//!
//! The scenario of `event_count_workers`, with the setting [`IdleWake`] instead of an event count. An add then returns
//! the idle subtrees. It ends on a full barrier of its own, which on x86-64 is part of the add anyway, so there is no
//! fence to pay for.
//!
//! * An idle subtree is one without an awake worker. Each has a slot to sleep on here, which counts its wakes, so that
//!   one that comes before the worker sleeps is not lost.
//! * A producer claims an idle subtree before it wakes its worker, so two producers never wake the same one. It can ask
//!   for a subtree nearby.
//! * A worker that blocks on something else has to hand its subtree to another worker first: nobody wakes the sleepers
//!   of a subtree that looks awake.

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

use joblet::{IdleMask, IdleWake, Joblet, Priority, ThreadContext, Tree, tree_settings};

// With this setting, an add returns the idle subtrees, and the tree has the methods to announce and to claim one.
tree_settings! {
    struct IdleWakeSettings {
        type IdleWake = IdleWake;
    }
}

type WorkTree = Tree<4, IdleWakeSettings>;
type WorkContext<'tree> = ThreadContext<'tree, 4, IdleWakeSettings>;

const NUM_FRAMES: u32 = 60;
const NUM_FRAME_JOBS: u32 = 64;
const NUM_BACKGROUND_JOBS_PER_FRAME: u32 = 4;

/// The misses in a row before a worker gets ready to sleep. A wake costs far more than a few more tries, which often
/// bridge the gap between two adds.
const NUM_MISSES_BEFORE_SLEEP: u32 = 32;

/// A made-up machine where every four cores share an L3 cache. Ask the operating system for the real layout.
const NUM_SUBTREES_PER_CLUSTER: u32 = 4;

/// Returns the subtrees of the cluster around a subtree.
const fn cluster_mask(subtree_index: u32) -> u64 {
    let first_subtree_index = subtree_index - subtree_index % NUM_SUBTREES_PER_CLUSTER;

    ((1 << NUM_SUBTREES_PER_CLUSTER) - 1) << first_subtree_index
}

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

/// Where the worker of one subtree sleeps, on cache lines of its own.
///
/// The slots belong to the program: the tree only tracks what subtrees are idle. The two work together like this:
///
/// * A worker calls `announce_idle`, tries one last removal, and checks `contains`, which only reads. Then it either
///   goes back to work with `cancel_idle`, or it sleeps here and calls that when it wakes.
/// * A producer hands the mask that an add returned to `WorkerPool::notify`, which claims idle subtrees and leaves a
///   token in the slot of each.
#[repr(align(128))]
struct SleepSlot {
    state: Mutex<SleepState>,
    condition: Condvar,
}

struct SleepState {
    /// The wakes that no worker has used up yet.
    num_tokens: u32,
    is_running: bool,
}

impl SleepSlot {
    const fn new() -> Self {
        Self {
            state: Mutex::new(SleepState {
                num_tokens: 0,
                is_running: true,
            }),
            condition: Condvar::new(),
        }
    }

    /// Sleeps until there is a token, and takes it. Returns false when the pool stops.
    fn wait(&self) -> bool {
        let mut state = self
            .condition
            .wait_while(self.state.lock().unwrap(), |state| {
                state.is_running && state.num_tokens == 0
            })
            .unwrap();

        if state.is_running {
            state.num_tokens -= 1;
        }

        state.is_running
    }

    fn wake(&self) {
        self.state.lock().unwrap().num_tokens += 1;
        self.condition.notify_one();
    }

    fn stop(&self) {
        self.state.lock().unwrap().is_running = false;
        self.condition.notify_all();
    }
}

struct WorkerPool<'tree> {
    tree: &'tree WorkTree,

    /// One per subtree.
    sleep_slots: Vec<SleepSlot>,

    /// The frame jobs and follow-up jobs left in this frame.
    num_outstanding: AtomicU32,

    num_frame_jobs_run: AtomicU64,
    num_follow_up_jobs_run: AtomicU64,
    num_background_jobs_run: AtomicU64,
}

impl WorkerPool<'_> {
    /// Wakes up to `max_wakes` workers for what an add returned, the ones near `subtree_index` first.
    ///
    /// The mask is usually empty, so this costs one branch. A thread that calls `boost_n` does the same with
    /// `Tree::idle_mask` when that raised something.
    fn notify(&self, mut idle_mask: IdleMask, max_wakes: u32, subtree_index: u32) {
        for _ in 0..max_wakes {
            if idle_mask.is_empty() {
                return;
            }

            // Any worker here runs any job, so every subtree is eligible.
            let Some(idle_subtree_index) = self.tree.claim_idle_worker(
                idle_mask,
                cluster_mask(subtree_index),
                WorkTree::ALL_SUBTREES_MASK,
            ) else {
                // Other producers woke them all.
                return;
            };

            self.sleep_slots
                .get(idle_subtree_index as usize)
                .expect("every subtree has a slot")
                .wake();

            // The mask is a snapshot: take out what this call has claimed.
            idle_mask.0 &= !(1 << idle_subtree_index);
        }
    }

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
                let idle_mask = unsafe {
                    self.tree
                        .add(context, follow_up.joblet(), Priority::High.into())
                };
                // Wakes a worker nearby, if any subtree is idle.
                self.notify(idle_mask, 1, context.subtree_index());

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

    fn run_worker(&self, mut context: WorkContext<'_>, sleep_slot: &SleepSlot) {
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

            // Ends on a full barrier, like every add: an add that the removal below misses sees this subtree idle.
            self.tree.announce_idle(&context);

            // The last removal. It has to come after `announce_idle`: the misses above prove nothing.
            if let Some(joblet) = self.tree.try_remove(&mut context) {
                // Before the job, so that nobody wakes this subtree while it runs. If somebody already did, the token
                // stays in the slot and the next wait returns at once.
                self.tree.cancel_idle(&context);
                self.run_job(&mut context, joblet);
                continue;
            }

            // A removal can hide a job from other threads for a moment, while it clears the traces of work that is gone.
            // A worker that was woken for that job may have missed it because of ours and be asleep again. Our removal
            // has put the trace of the job back by now, so look once more. This only reads: another removal could hide
            // a job again.
            if self.tree.contains(WorkTree::ALL_PRIORITIES_MASK) {
                self.tree.cancel_idle(&context);
                continue;
            }

            if !sleep_slot.wait() {
                break;
            }

            // The token may be an old one, and then the subtree still counts as idle.
            self.tree.cancel_idle(&context);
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

    // One subtree per thread.
    let num_threads = num_threads();
    let num_workers = num_threads - 1;
    let tree = WorkTree::new(num_threads).expect("no memory for the tree");
    let mut render_context = WorkContext::with_subtree(&tree, num_workers);

    let pool = WorkerPool {
        tree: &tree,
        sleep_slots: (0..num_threads).map(|_| SleepSlot::new()).collect(),
        num_outstanding: AtomicU32::new(0),
        num_frame_jobs_run: AtomicU64::new(0),
        num_follow_up_jobs_run: AtomicU64::new(0),
        num_background_jobs_run: AtomicU64::new(0),
    };

    let begin = Instant::now();

    std::thread::scope(|scope| {
        // The render thread has the last subtree and never sleeps.
        for (worker_index, sleep_slot) in (0..num_workers).zip(&pool.sleep_slots) {
            let context = WorkContext::with_subtree(&tree, worker_index);
            let pool = &pool;
            scope.spawn(move || pool.run_worker(context, sleep_slot));
        }

        for background_jobs in background_jobs.chunks(NUM_BACKGROUND_JOBS_PER_FRAME as usize) {
            // Every frame job and its follow-up job.
            pool.num_outstanding
                .store(NUM_FRAME_JOBS * 2, Ordering::Relaxed);

            // SAFETY: the jobs outlive the tree and stay where they are. The last frame is done, so its jobs are out of
            // the tree. The priority is below 4.
            let idle_mask = unsafe {
                tree.add_batch(&mut render_context, &frame_joblets, Priority::High.into())
            };
            // A batch returns one mask, which it reads after its last publish.
            pool.notify(idle_mask, NUM_FRAME_JOBS, num_workers);

            for job in background_jobs {
                // SAFETY: as above, and every background job is added once.
                let idle_mask =
                    unsafe { tree.add(&mut render_context, job.joblet(), Priority::Low.into()) };
                pool.notify(idle_mask, 1, num_workers);
            }

            // Help out rather than wait. Acquire pairs with the release of the last job.
            while pool.num_outstanding.load(Ordering::Acquire) != 0 {
                pool.run_one(&mut render_context);
            }
        }

        // The scope waits for the workers to end. The background jobs that they leave run below.
        pool.sleep_slots.iter().for_each(SleepSlot::stop);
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
