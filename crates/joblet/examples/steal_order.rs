// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Workers that steal from their neighbors first, and from far away only after a wait.
//!
//! A job with a lot of data in a cache is expensive to run elsewhere. A worker can start with a narrow steal mask, here
//! the other thread of its core, and widen it to its cluster and then to everyone when it keeps missing. The tree knows
//! nothing about the machine: the masks hold all of it. This pays off for pinned threads and jobs with a lot of data.
//! For small jobs, stay with [`Tree::try_remove`].
//!
//! One thread plays all the workers, on a clock that it moves by hand, so that the output is always the same.

#![expect(
    unsafe_code,
    reason = "a tree holds pointers to jobs, and the caller vouches for them"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "a worker is an index below NUM_WORKERS, and a tier one below NUM_TIERS"
)]

use core::ptr::NonNull;

use joblet::{Joblet, Priority, ThreadContext, Tree};

// A made-up machine with pinned threads: 4 cores of 2 threads, and 2 cores per cluster, which share an L3 cache. A real
// program asks the operating system, for example with `GetLogicalProcessorInformationEx` on Windows. Where threads
// cannot be pinned, as on Apple Silicon, use the plain `try_remove`.
const NUM_WORKERS: u32 = 8;
const NUM_THREADS_PER_CORE: u32 = 2;
const NUM_CORES_PER_CLUSTER: u32 = 2;

/// The other thread of the core, the cluster, everyone.
const NUM_TIERS: usize = 3;

/// How long a worker misses before it moves on to the next tier.
const WIDEN_AFTER_NS: u64 = 250;

/// The time between two attempts of a worker that waits.
const STEP_NS: u64 = 100;

type Context<'tree> = ThreadContext<'tree, 4>;

const fn core_of(worker: u32) -> u32 {
    worker / NUM_THREADS_PER_CORE
}

const fn cluster_of(worker: u32) -> u32 {
    core_of(worker) / NUM_CORES_PER_CLUSTER
}

/// Returns the steal mask of every tier of a worker: bit N is subtree N, which is the one of worker N.
///
/// The bit of the worker itself is not needed: a removal looks in the own subtree whatever the mask is.
fn steal_masks_of(worker: u32) -> [u64; NUM_TIERS] {
    let mask_of = |is_near: fn(u32, u32) -> bool| {
        (0..NUM_WORKERS)
            .filter(|&other| other != worker && is_near(other, worker))
            .fold(0, |mask, other| mask | 1 << other)
    };

    [
        mask_of(|other, worker| core_of(other) == core_of(worker)),
        mask_of(|other, worker| cluster_of(other) == cluster_of(worker)),
        Tree::<4>::ALL_SUBTREES_MASK,
    ]
}

/// The joblet comes first, so that a pointer to one converts to a pointer to the other.
#[repr(C)]
struct Job {
    joblet: Joblet,
    owner: u32,
    priority: Priority,
}

/// A tree that owns boxed jobs. Nothing else gets into it, which makes these methods safe to call.
struct JobTree(Tree<4>);

impl JobTree {
    /// Adds a job to the subtree of the worker `owner`.
    fn add(&self, contexts: &mut [Context<'_>], owner: u32, priority: Priority) {
        let job = Box::leak(Box::new(Job {
            joblet: Joblet::new(),
            owner,
            priority,
        }));
        let joblet = NonNull::from(job).cast::<Joblet>();

        // SAFETY: a `Priority` is below 4. The job is new, so it is in no tree. It stays in its box, which only a removal
        // gets back, and it can be sent to other threads.
        unsafe {
            self.0
                .add(&mut contexts[owner as usize], joblet, priority.into());
        };
    }

    /// Tries to take a job. The worker looks in its own subtree first, and only steals from those in `steal_mask`.
    fn try_remove(&self, context: &mut Context<'_>, steal_mask: u64) -> Option<Box<Job>> {
        let joblet =
            self.0
                .try_remove_masked(context, Tree::<4>::ALL_PRIORITIES_MASK, steal_mask)?;

        // SAFETY: `add` is the only way into the tree, so this is a leaked box, and a joblet comes back once.
        Some(unsafe { Box::from_raw(joblet.cast::<Job>().as_ptr()) })
    }
}

/// Which tier a worker steals from. A hit goes back to the first one, and a wait moves on to the next one.
///
/// A narrow mask can make a worker miss, but it never hides more important work: rather than less important work inside
/// the mask, a removal takes what is outside.
struct StealPolicy {
    masks: [u64; NUM_TIERS],
    tier: usize,
    wait_start_ns: Option<u64>,
}

impl StealPolicy {
    fn new(worker: u32) -> Self {
        Self {
            masks: steal_masks_of(worker),
            tier: 0,
            wait_start_ns: None,
        }
    }

    /// Tries to take a job. A real worker reads the cycle counter of its core for `now_ns`, and only after a miss.
    fn try_acquire(
        &mut self,
        tree: &JobTree,
        context: &mut Context<'_>,
        now_ns: u64,
    ) -> Option<Box<Job>> {
        let job = tree.try_remove(context, self.masks[self.tier]);

        if job.is_some() {
            self.tier = 0;
            self.wait_start_ns = None;
            return job;
        }

        let wait_start_ns = *self.wait_start_ns.get_or_insert(now_ns);

        if now_ns - wait_start_ns >= WIDEN_AFTER_NS && self.tier + 1 < NUM_TIERS {
            self.tier += 1;
            self.wait_start_ns = Some(now_ns);
        }

        None
    }

    /// Tries again and again until `limit_ns` has passed, and moves the clock along.
    fn wait_for_job(
        &mut self,
        tree: &JobTree,
        context: &mut Context<'_>,
        now_ns: &mut u64,
        limit_ns: u64,
    ) -> Option<Box<Job>> {
        let end_ns = *now_ns + limit_ns;

        while *now_ns <= end_ns {
            let job = self.try_acquire(tree, context, *now_ns);
            if job.is_some() {
                return job;
            }

            *now_ns += STEP_NS;
        }

        None
    }
}

/// Checks who added the job that worker 0 took, and at which priority.
fn check(now_ns: u64, job: Option<Box<Job>>, owner: u32, priority: Priority) {
    let job = job.expect("worker 0 missed a job");

    let distance = if job.owner == 0 {
        "its own subtree"
    } else if core_of(job.owner) == core_of(0) {
        "the other thread of its core"
    } else if cluster_of(job.owner) == cluster_of(0) {
        "its cluster"
    } else {
        "the other cluster"
    };

    println!(
        "  t = {now_ns:4} ns: worker 0 takes a {:?} job from {distance}, worker {}",
        job.priority, job.owner
    );
    assert_eq!(
        (job.owner, job.priority),
        (owner, priority),
        "worker 0 took another job first"
    );
}

fn main() {
    let tree = JobTree(Tree::new(NUM_WORKERS).expect("out of memory"));

    let mut contexts: Vec<_> = (0..NUM_WORKERS)
        .map(|worker| ThreadContext::with_subtree(&tree.0, worker))
        .collect();

    // Worker 0 steals from 1, then from 1 to 3, then from everyone.
    let mut policy = StealPolicy::new(0);
    let mut now_ns = 0;

    println!(
        "Worker 0 holds a job, and so do worker 3 in its cluster and worker 5 in the other cluster."
    );
    tree.add(&mut contexts, 0, Priority::Low);
    tree.add(&mut contexts, 3, Priority::Low);
    tree.add(&mut contexts, 5, Priority::Low);

    // The own job comes first, whatever the others hold.
    let job = policy.wait_for_job(&tree, &mut contexts[0], &mut now_ns, 0);
    check(now_ns, job, 0, Priority::Low);

    println!("Worker 0 has nothing of its own. It waits, then steals from its cluster.");
    now_ns += STEP_NS;
    let wait_start_ns = now_ns;

    // Nothing in the own subtree, nor in the one of the other thread of the core: one wait, and the cluster is next.
    let job = policy.wait_for_job(&tree, &mut contexts[0], &mut now_ns, 2000);
    check(now_ns, job, 3, Priority::Low);
    assert!(
        now_ns - wait_start_ns >= WIDEN_AFTER_NS,
        "worker 0 did not wait before it went to its cluster"
    );

    println!(
        "Only the other cluster holds work. Worker 0 waits for two tiers before it steals there."
    );
    now_ns += STEP_NS;
    let wait_start_ns = now_ns;

    // The hit went back to the first tier, so it takes two waits to get to the other cluster.
    let job = policy.wait_for_job(&tree, &mut contexts[0], &mut now_ns, 2000);
    check(now_ns, job, 5, Priority::Low);
    assert!(
        now_ns - wait_start_ns >= 2 * WIDEN_AFTER_NS,
        "worker 0 did not wait before it went to the other cluster"
    );

    // The priority wins over the steal mask, and over the work of its own: worker 0 does not have to wait.
    println!("Worker 0 holds low work, and a realtime job arrives in the other cluster.");
    tree.add(&mut contexts, 0, Priority::Low);
    tree.add(&mut contexts, 0, Priority::Low);
    tree.add(&mut contexts, 6, Priority::Realtime);

    for (owner, priority) in [
        (6, Priority::Realtime),
        (0, Priority::Low),
        (0, Priority::Low),
    ] {
        now_ns += STEP_NS;

        let job = policy.wait_for_job(&tree, &mut contexts[0], &mut now_ns, 0);
        check(now_ns, job, owner, priority);
        assert_eq!(policy.tier, 0, "worker 0 went past its first tier");
    }

    assert_eq!(
        tree.0.stats().num_total_joblets,
        0,
        "a job is still in the tree"
    );
    println!("Done: worker 0 took 6 jobs in the steal order, and the realtime job first.");
}
