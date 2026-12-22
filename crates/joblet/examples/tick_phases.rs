// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Frames that run in phases, on priorities that do the ordering.
//!
//! Every frame has three phases: pre-physics, physics and post-physics. A job adds its follow-up job to the next phase
//! while its own still runs. The tree knows nothing about phases. Each one has two priorities of its own:
//!
//! | 0        | 1    | 2, 3        | 4, 5    | 6, 7         | 8      | 9   |
//! |----------|------|-------------|---------|--------------|--------|-----|
//! | realtime | high | pre-physics | physics | post-physics | render | low |
//!
//! * **Workers look ahead.** When a phase runs out of jobs, the next one is the most important work that is left, and
//!   idle workers start on it. Keep such jobs short, because nothing interrupts them.
//! * **Rendering gets a share.** Its jobs are less important than all phases. One removal in eight tries them first.
//! * **Frames do not mix.** Priorities cannot wrap around, so jobs for the next frame wait in a list until it starts.
//!
//! A boost moves a job up by one priority, which can take it into another phase: do not use `boost_n` with this.
//!
//! The benchmarks of the C++ library measure this scheme: see "A frame in phases" in its
//! `docs/benchmarks/priorities.md`.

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
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;

use joblet::{Joblet, MAX_PRIORITIES, ThreadContext, Tree};

const NUM_PHASES: u32 = 3;

/// The priorities before it are for work that is more important than any phase.
const FIRST_PHASE_PRIORITY: u32 = 2;
const RENDER_PRIORITY: u32 = FIRST_PHASE_PRIORITY + NUM_PHASES * 2;
const LOW_PRIORITY: u32 = RENDER_PRIORITY + 1;
const NUM_PRIORITIES: usize = LOW_PRIORITY as usize + 1;

type FrameTree = Tree<NUM_PRIORITIES>;
type FrameContext<'tree> = ThreadContext<'tree, NUM_PRIORITIES>;

const PRE_PHYSICS: u32 = 0;
const PHYSICS: u32 = 1;
const POST_PHYSICS: u32 = 2;

/// The two priorities of a phase.
#[derive(Clone, Copy)]
enum Tier {
    High,
    Normal,
}

const fn phase_priority(phase: u32, tier: Tier) -> u32 {
    FIRST_PHASE_PRIORITY + phase * 2 + tier as u32
}

/// Returns the priorities without the ones of the phases that are over, so that removals do not look at them.
///
/// The phases to come stay in: workers look ahead, and no follow-up job that was added early is ever out of reach.
const fn live_priority_mask(phase: u32) -> u32 {
    let below_first_phase = (1 << FIRST_PHASE_PRIORITY) - 1;
    let below_live_phase = (1 << phase_priority(phase, Tier::High)) - 1;

    FrameTree::ALL_PRIORITIES_MASK & !(below_live_phase & !below_first_phase)
}

const _: () = {
    assert!(
        NUM_PRIORITIES <= MAX_PRIORITIES,
        "room for five phases at most"
    );
    assert!(
        phase_priority(PRE_PHYSICS, Tier::High) == 2,
        "the first phase priority"
    );
    assert!(
        phase_priority(POST_PHYSICS, Tier::Normal) == 7,
        "the last phase priority"
    );
    assert!(
        live_priority_mask(PRE_PHYSICS) == 0b11_1111_1111,
        "all are live"
    );
    assert!(
        live_priority_mask(PHYSICS) == 0b11_1111_0011,
        "without pre-physics"
    );
    assert!(
        live_priority_mask(POST_PHYSICS) == 0b11_1100_0011,
        "without pre-physics and physics"
    );
};

// Phases have ids that count up over all frames, so the one after post-physics is the pre-physics of the next frame.
// `Scheduler::add_phase_job` compares them, so that no job goes into a phase that is over.

const fn phase_id(frame: u32, phase: u32) -> u32 {
    frame * NUM_PHASES + phase
}

const fn frame_of(phase_id: u32) -> u32 {
    phase_id / NUM_PHASES
}

const fn phase_of(phase_id: u32) -> u32 {
    phase_id % NUM_PHASES
}

const NUM_FRAMES: u32 = 60;
const NUM_CHAINS_PER_FRAME: u32 = 64;
const NUM_RENDER_JOBS_PER_FRAME: u32 = 8;

/// One post-physics job in this many adds a job to the next frame.
const NEXT_FRAME_PERIOD: u32 = 8;

/// The most render jobs in the tree at a time. They come faster than their share runs them, and would fill it up.
const RENDER_BUDGET: u32 = 16;

/// One removal in this many tries a render job first. This counts jobs, not time: choose it from the length of yours.
const RENDER_SHARE_PERIOD: u32 = 8;

enum JobKind {
    /// Adds its follow-up job, if any, to the phase after its own.
    Phase {
        tier: Tier,
        follow_up: Option<usize>,
    },
    Render,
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
    num_iterations: u32,
    /// The phase that it belongs to, once it is added.
    phase_id: AtomicU32,
    value: AtomicU32,

    // For the checks at the end.
    num_runs: AtomicU32,
    ran_in_phase_id: AtomicU32,
}

impl Job {
    const fn new(kind: JobKind, num_iterations: u32, value: u32) -> Self {
        Self {
            joblet: Joblet::new(),
            kind,
            num_iterations,
            phase_id: AtomicU32::new(0),
            value: AtomicU32::new(value),
            num_runs: AtomicU32::new(0),
            ran_in_phase_id: AtomicU32::new(0),
        }
    }

    /// Returns the pointer that the tree takes. It comes from the job, not from its joblet: a pointer made from the
    /// field could not be turned back into one to the job.
    fn joblet(&self) -> NonNull<Joblet> {
        NonNull::from(self).cast()
    }

    /// Stands in for real work.
    fn compute(&self) -> u32 {
        let value = (0..self.num_iterations)
            .fold(self.value.load(Ordering::Relaxed), |value, _| {
                value.wrapping_mul(1664525).wrapping_add(1013904223)
            });

        self.value.store(value, Ordering::Relaxed);
        value
    }
}

/// The indices of the jobs that a frame starts with. The other ones follow from them.
struct Frame {
    pre_physics: Vec<usize>,
    render: Vec<usize>,
}

fn push_job(jobs: &mut Vec<Job>, job: Job) -> usize {
    jobs.push(job);
    jobs.len() - 1
}

/// Creates a job for each phase, the last one with this follow-up job. Returns the first one.
fn push_chain(
    jobs: &mut Vec<Job>,
    tier: Tier,
    num_iterations: u32,
    value: u32,
    follow_up: Option<usize>,
) -> usize {
    let mut push_phase = |num_iterations, value, follow_up| {
        push_job(
            jobs,
            Job::new(JobKind::Phase { tier, follow_up }, num_iterations, value),
        )
    };

    let post_physics = push_phase(256, 0, follow_up);
    let physics = push_phase(256, 0, Some(post_physics));
    push_phase(num_iterations, value, Some(physics))
}

fn create_frames() -> (Vec<Job>, Vec<Frame>) {
    let mut jobs = Vec::new();

    // The jobs that the frame after the current one gets from it. From the last frame to the first, because a job has
    // to know the one that follows it.
    let mut next_frame_jobs = Vec::new();

    let mut frames: Vec<_> = (0..NUM_FRAMES)
        .rev()
        .map(|frame_index| {
            let pre_physics = (0..NUM_CHAINS_PER_FRAME)
                .map(|index| {
                    let tier = if index % 2 == 0 {
                        Tier::High
                    } else {
                        Tier::Normal
                    };

                    // A few long jobs, so that the phase has a tail in which the other workers look ahead.
                    let num_iterations = if index % 16 == 0 { 256 * 32 } else { 256 };

                    let follow_up = index
                        .is_multiple_of(NEXT_FRAME_PERIOD)
                        .then(|| next_frame_jobs.pop())
                        .flatten();

                    push_chain(&mut jobs, tier, num_iterations, index, follow_up)
                })
                .collect();

            let render = (0..NUM_RENDER_JOBS_PER_FRAME)
                .map(|index| push_job(&mut jobs, Job::new(JobKind::Render, 256, index)))
                .collect();

            // No frame comes before the first one.
            if frame_index != 0 {
                next_frame_jobs.extend(
                    (0..NUM_CHAINS_PER_FRAME / NEXT_FRAME_PERIOD)
                        .map(|_| push_chain(&mut jobs, Tier::High, 256, 0, None)),
                );
            }

            Frame {
                pre_physics,
                render,
            }
        })
        .collect();

    frames.reverse();
    (jobs, frames)
}

/// What a thread needs to run jobs: two contexts on the same subtree.
///
/// A context remembers where its last removal stopped, whatever the priority. With one for both kinds of removals, the
/// phases would decide what render jobs get found, and could leave some of them out for long.
struct Worker<'tree> {
    context: FrameContext<'tree>,
    render_context: FrameContext<'tree>,
    num_removals: u32,
    num_render_shares: u32,
}

impl<'tree> Worker<'tree> {
    fn new(tree: &'tree FrameTree, subtree_index: u32) -> Self {
        Self {
            context: FrameContext::with_subtree(tree, subtree_index),
            render_context: FrameContext::with_subtree(tree, subtree_index),
            num_removals: 0,
            num_render_shares: 0,
        }
    }
}

/// Keeps values that different threads write apart.
#[repr(align(128))]
struct CacheLine<T>(T);

struct Scheduler<'a> {
    tree: &'a FrameTree,
    jobs: &'a [Job],

    current_phase_id: CacheLine<AtomicU32>,

    /// The jobs left in each phase of this frame. Once one is 0 and its phase is the current one, it stays 0: only a
    /// job of an earlier phase could add another.
    num_outstanding: CacheLine<[AtomicU32; NUM_PHASES as usize]>,

    num_render_jobs_in_tree: CacheLine<AtomicU32>,

    /// The jobs that wait for the next frame.
    next_frame_jobs: Mutex<Vec<usize>>,
}

impl<'a> Scheduler<'a> {
    fn job(&self, job_index: usize) -> &'a Job {
        self.jobs.get(job_index).expect("jobs link to jobs")
    }

    fn num_outstanding_in(&self, phase: u32) -> &AtomicU32 {
        self.num_outstanding
            .0
            .get(phase as usize)
            .expect("three phases")
    }

    /// Adds a job to a phase, or to the current one if that phase is over. A job for the next frame waits.
    fn add_phase_job(&self, worker: &mut Worker<'_>, job_index: usize, phase_id: u32) {
        let job = self.job(job_index);
        let JobKind::Phase { tier, .. } = job.kind else {
            return;
        };

        // Sees the current frame at least: the caller runs a job of it, or starts it.
        let current_phase_id = self.current_phase_id.0.load(Ordering::Acquire);
        let phase_id = phase_id.max(current_phase_id);
        job.phase_id.store(phase_id, Ordering::Relaxed);

        // In the tree, the pre-physics of the next frame would come before the post-physics of this one. This way,
        // every job of a frame runs before the next frame starts.
        if frame_of(phase_id) != frame_of(current_phase_id) {
            self.next_frame_jobs.lock().unwrap().push(job_index);
            return;
        }

        // Count it first: once it is in the tree, another worker can finish it at any time.
        let phase = phase_of(phase_id);
        self.num_outstanding_in(phase)
            .fetch_add(1, Ordering::Relaxed);

        // SAFETY: the jobs outlive the threads and the tree, and stay where they are. Each is added once, by its frame or
        // by the one job that it follows. The priority is one of a phase, all below `NUM_PRIORITIES`.
        unsafe {
            self.tree.add(
                &mut worker.context,
                job.joblet(),
                phase_priority(phase, tier),
            );
        }
    }

    /// Adds a render job, with the context that only render jobs use.
    fn add_render_job(&self, worker: &mut Worker<'_>, job_index: usize) {
        self.num_render_jobs_in_tree
            .0
            .fetch_add(1, Ordering::Relaxed);

        // SAFETY: as above. The backlog has each render job once.
        unsafe {
            self.tree.add(
                &mut worker.render_context,
                self.job(job_index).joblet(),
                RENDER_PRIORITY,
            );
        }
    }

    /// Removes a job: a render job first when it is time for one, and otherwise the most important one that is left.
    fn try_remove(&self, worker: &mut Worker<'_>) -> Option<NonNull<Joblet>> {
        worker.num_removals += 1;

        // The share of the rendering, so that it also gets ahead while the phases have a lot to do.
        if worker.num_removals.is_multiple_of(RENDER_SHARE_PERIOD) {
            let joblet = self.tree.try_remove_masked(
                &mut worker.render_context,
                1 << RENDER_PRIORITY,
                FrameTree::ALL_SUBTREES_MASK,
            );

            if joblet.is_some() {
                worker.num_render_shares += 1;
                return joblet;
            }
        }

        // Relaxed: with an old phase, this only looks at a few empty priorities more.
        let phase = phase_of(self.current_phase_id.0.load(Ordering::Relaxed));

        // A masked removal can stop at a trace of work that is gone in its own subtree, such as the other context leaves
        // behind. The plain one goes on to all subtrees, and only its misses are good enough to sleep on.
        self.tree
            .try_remove_masked(
                &mut worker.context,
                live_priority_mask(phase),
                FrameTree::ALL_SUBTREES_MASK,
            )
            .or_else(|| self.tree.try_remove(&mut worker.context))
    }

    /// Removes a job and runs it. Returns false on a miss.
    fn run_one(&self, worker: &mut Worker<'_>) -> bool {
        let Some(joblet) = self.try_remove(worker) else {
            return false;
        };

        // SAFETY: the tree only gets the pointers of `Job::joblet`, from jobs that outlive every thread that removes. Jobs
        // are only ever shared, so a reference is fine even if somebody else still has one.
        let job = unsafe { joblet.cast::<Job>().as_ref() };

        job.ran_in_phase_id.store(
            self.current_phase_id.0.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        job.num_runs.fetch_add(1, Ordering::Relaxed);
        let value = job.compute();

        match job.kind {
            JobKind::Phase { follow_up, .. } => {
                let phase_id = job.phase_id.load(Ordering::Relaxed);

                if let Some(follow_up) = follow_up {
                    self.job(follow_up).value.store(value, Ordering::Relaxed);
                    self.add_phase_job(worker, follow_up, phase_id + 1);
                }

                // Last: the phase is over at zero, and by then the next one has to count the follow-up job. Release, so
                // that the frame thread sees that count.
                self.num_outstanding_in(phase_of(phase_id))
                    .fetch_sub(1, Ordering::Release);
            }
            JobKind::Render => {
                self.num_render_jobs_in_tree
                    .0
                    .fetch_sub(1, Ordering::Relaxed);
            }
        }

        true
    }
}

/// The render jobs of all frames so far, which go into the tree as others leave it.
struct RenderBacklog {
    jobs: Vec<usize>,
    num_added: usize,
}

impl RenderBacklog {
    /// Adds render jobs until the tree holds `RENDER_BUDGET` of them, or none are left.
    fn top_up(&mut self, scheduler: &Scheduler<'_>, worker: &mut Worker<'_>) {
        while scheduler.num_render_jobs_in_tree.0.load(Ordering::Relaxed) < RENDER_BUDGET
            && let Some(&job_index) = self.jobs.get(self.num_added)
        {
            scheduler.add_render_job(worker, job_index);
            self.num_added += 1;
        }
    }
}

/// Runs all frames, on the thread that calls it and with the help of the workers.
fn run_frames(
    scheduler: &Scheduler<'_>,
    frames: &[Frame],
    worker: &mut Worker<'_>,
    render_backlog: &mut RenderBacklog,
) {
    for (frame_index, frame) in (0..).zip(frames) {
        for phase in 0..NUM_PHASES {
            // The phases before it are over, so its jobs are the most important ones now.
            scheduler
                .current_phase_id
                .0
                .store(phase_id(frame_index, phase), Ordering::Release);

            if phase == PRE_PHYSICS {
                // The last frame is over, so nobody adds to this list now.
                let held_jobs = core::mem::take(&mut *scheduler.next_frame_jobs.lock().unwrap());

                for &job_index in held_jobs.iter().chain(&frame.pre_physics) {
                    scheduler.add_phase_job(worker, job_index, phase_id(frame_index, phase));
                }

                render_backlog.jobs.extend(&frame.render);
            }

            // Help out until the phase is over. Acquire pairs with the release of its last job.
            while scheduler.num_outstanding_in(phase).load(Ordering::Acquire) != 0 {
                render_backlog.top_up(scheduler, worker);
                scheduler.run_one(worker);
            }
        }
    }
}

fn main() {
    // The jobs come first, so that they are still alive when the tree and the threads are gone.
    let (jobs, frames) = create_frames();

    // One subtree per thread, the one that runs the frames included.
    let num_cores =
        std::thread::available_parallelism().map_or(2, |num_cores| num_cores.get() as u32);
    let num_threads = num_cores.clamp(2, FrameTree::MAX_SUBTREES);
    let num_workers = num_threads - 1;
    let tree = FrameTree::new(num_threads).expect("no memory for the tree");
    let mut frame_worker = Worker::new(&tree, num_workers);

    let scheduler = Scheduler {
        tree: &tree,
        jobs: &jobs,
        current_phase_id: CacheLine(AtomicU32::new(0)),
        num_outstanding: CacheLine([const { AtomicU32::new(0) }; NUM_PHASES as usize]),
        num_render_jobs_in_tree: CacheLine(AtomicU32::new(0)),
        next_frame_jobs: Mutex::new(Vec::new()),
    };
    let mut render_backlog = RenderBacklog {
        jobs: Vec::new(),
        num_added: 0,
    };

    let is_running = AtomicBool::new(true);

    let num_worker_render_shares: u32 = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..num_workers)
            .map(|worker_index| {
                let mut worker = Worker::new(&tree, worker_index);
                let (scheduler, is_running) = (&scheduler, &is_running);

                scope.spawn(move || {
                    // To keep it short, workers do not sleep here. See `event_count_workers` for that.
                    while is_running.load(Ordering::Relaxed) {
                        if !scheduler.run_one(&mut worker) {
                            std::thread::yield_now();
                        }
                    }

                    worker.num_render_shares
                })
            })
            .collect();

        run_frames(&scheduler, &frames, &mut frame_worker, &mut render_backlog);
        is_running.store(false, Ordering::Relaxed);

        threads
            .into_iter()
            .map(|thread| thread.join().expect("a worker panicked"))
            .sum()
    });

    // The render jobs that are left, on this thread alone.
    while render_backlog.num_added < render_backlog.jobs.len()
        || scheduler.num_render_jobs_in_tree.0.load(Ordering::Relaxed) != 0
    {
        render_backlog.top_up(&scheduler, &mut frame_worker);
        scheduler.run_one(&mut frame_worker);
    }

    let num_render_shares = num_worker_render_shares + frame_worker.num_render_shares;
    // Its contexts hand their free entries back to the tree, like those of the workers that ended.
    drop(frame_worker);

    // Every job runs once. One of a phase may run before that phase, but never after it.
    let mut num_phase_jobs = 0;
    let mut num_render_jobs = 0;
    let mut num_early = 0;

    for job in &jobs {
        assert_eq!(job.num_runs.load(Ordering::Relaxed), 1, "runs of a job");

        if matches!(job.kind, JobKind::Render) {
            num_render_jobs += 1;
            continue;
        }

        let phase_id = job.phase_id.load(Ordering::Relaxed);
        let ran_in_phase_id = job.ran_in_phase_id.load(Ordering::Relaxed);

        assert!(ran_in_phase_id <= phase_id, "a job ran after its phase");
        num_phase_jobs += 1;
        num_early += u32::from(ran_in_phase_id < phase_id);
    }

    println!(
        "{num_workers} workers and the frame thread, {NUM_PRIORITIES} priorities for {NUM_PHASES} phases"
    );
    println!("{num_phase_jobs} phase jobs run, {num_early} of them ahead of their phase");
    println!("{num_render_jobs} render jobs run, {num_render_shares} of them through their share");

    let num_chains = NUM_FRAMES * NUM_CHAINS_PER_FRAME
        + (NUM_FRAMES - 1) * (NUM_CHAINS_PER_FRAME / NEXT_FRAME_PERIOD);
    assert_eq!(num_phase_jobs, num_chains * NUM_PHASES, "phase jobs");
    assert_eq!(
        num_render_jobs,
        NUM_FRAMES * NUM_RENDER_JOBS_PER_FRAME,
        "render jobs"
    );
    assert!(
        scheduler.next_frame_jobs.lock().unwrap().is_empty(),
        "jobs left for the next frame"
    );
    assert_eq!(
        tree.stats().num_total_joblets,
        0,
        "joblets left in the tree"
    );
}
