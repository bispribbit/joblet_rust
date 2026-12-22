// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Every operation of the tree at once, from several threads, on trees so small that they spill, steal and clear their
//! masks all the time.
//!
//! This is not a port of a C++ test. It is small enough for Miri, which checks the pointers, the data races and the
//! weak memory orderings on the way:
//!
//! ```text
//! MIRIFLAGS="-Zmiri-many-seeds=0..16" cargo +nightly miri test -p joblet --test small_tree
//! ```

#![expect(
    unsafe_code,
    reason = "the tree holds pointers to jobs that it does not own"
)]
#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::unwrap_used,
    reason = "generic test bodies, like the #[test] functions that these lints leave alone: a panic fails the test"
)]

use core::cell::UnsafeCell;
use core::marker::PhantomData;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU32, Ordering};
use std::thread;

use joblet::{
    BoostContext, IdleMask, IdleWake, Joblet, JobletPtr, MultiDomain, SingleDomain, SingleSubtree,
    ThreadContext, Topology, Tree, TreeSettings,
};

const NUM_PRIORITIES: u32 = 3;
const NUM_WORKERS: u32 = 3;
const BATCH_SIZE: u32 = 3;
const NUM_ROUNDS: u32 = if cfg!(miri) { 6 } else { 2000 };
const NUM_JOBS_PER_WORKER: u32 = NUM_ROUNDS * (1 + BATCH_SIZE);
const TAG: u32 = 5;

/// Two leaves of two entries per subtree, and tagged pointers and idle wakes.
struct Tiny<T, const DEFER_CLEAR: bool>(PhantomData<T>);

impl<T: Topology, const DEFER_CLEAR: bool> TreeSettings for Tiny<T, DEFER_CLEAR> {
    type Topology = T;
    type Handle = JobletPtr;
    type IdleWake = IdleWake;

    const DEFER_CACHED_LEAF_CLEAR: bool = DEFER_CLEAR;
    const NUM_LEAF_NODES_PER_SUBTREE: u32 = 2;
    const NUM_JOBLETS_PER_LEAF_NODE: u32 = 2;
}

type TinyTree<S> = Tree<{ NUM_PRIORITIES as usize }, S>;

#[repr(C)]
struct Job {
    joblet: Joblet,
    /// Written without atomics by the thread that adds the job, and then by the one that removes it: the tree has to
    /// order the two.
    num_runs: UnsafeCell<u32>,
}

// SAFETY: a job belongs to one thread at a time. The tree hands it over.
unsafe impl Sync for Job {}

impl Job {
    const fn new() -> Self {
        Self {
            joblet: Joblet::new(),
            num_runs: UnsafeCell::new(0),
        }
    }

    /// Gets the job ready for the tree. Call it once, on the thread that adds the job.
    fn prepare(&self) -> JobletPtr {
        // SAFETY: the job is in no tree yet, so this thread has it alone.
        unsafe { *self.num_runs.get() = 1 };

        JobletPtr::new(NonNull::from(self).cast(), TAG)
    }

    /// Runs a job that a removal returned.
    fn run(handle: JobletPtr) {
        assert_eq!(handle.tag(), TAG, "the tag travels with the joblet");

        // SAFETY: the pointer comes from `prepare`, and the jobs outlive the tree.
        let job = unsafe { handle.joblet().cast::<Self>().as_ref() };
        // SAFETY: the job is out of the tree, so this thread has it alone.
        unsafe { *job.num_runs.get() += 1 };
    }
}

fn work<S: TreeSettings<Handle = JobletPtr, IdleWake = IdleWake>>(
    tree: &TinyTree<S>,
    worker: u32,
    jobs: &[Job],
    num_run: &AtomicU32,
    num_jobs: u32,
) {
    let mut context = ThreadContext::with_subtree(tree, worker);
    let run = |handle| {
        Job::run(handle);
        num_run.fetch_add(1, Ordering::Relaxed);
    };

    for (round, jobs) in (worker..).zip(jobs.chunks(1 + BATCH_SIZE as usize)) {
        let (single, batch) = jobs.split_first().unwrap();

        // SAFETY: the jobs outlive the tree, are added once, and may run on any thread.
        let idle_mask: IdleMask =
            unsafe { tree.add(&mut context, single.prepare(), round % NUM_PRIORITIES) };
        tree.claim_idle_worker(idle_mask, 1 << worker, u64::MAX);

        let batch: Vec<_> = batch.iter().map(Job::prepare).collect();
        // SAFETY: as above.
        let _: IdleMask =
            unsafe { tree.add_batch(&mut context, &batch, (round + 1) % NUM_PRIORITIES) };

        tree.try_remove(&mut context).map(run);
        tree.try_remove_masked(&mut context, 1 << (round % NUM_PRIORITIES), u64::MAX)
            .map(run);

        if round % 4 == 0 {
            context.flush();
        }
    }

    while num_run.load(Ordering::Relaxed) < num_jobs {
        tree.announce_idle(&context);
        let removed = tree.try_remove_final(&mut context, u32::MAX, u64::MAX);
        tree.cancel_idle(&context);

        if removed.map(run).is_none() {
            thread::yield_now();
        }
    }
}

fn check<S: TreeSettings<Handle = JobletPtr, IdleWake = IdleWake>>(tree: Option<TinyTree<S>>) {
    let num_jobs = NUM_WORKERS * NUM_JOBS_PER_WORKER;
    let jobs: Vec<Job> = (0..num_jobs).map(|_| Job::new()).collect();
    let tree = tree.unwrap();
    let num_run = AtomicU32::new(0);

    thread::scope(|scope| {
        for (worker, jobs) in (0..).zip(jobs.chunks(NUM_JOBS_PER_WORKER as usize)) {
            let (tree, num_run) = (&tree, &num_run);
            scope.spawn(move || work(tree, worker, jobs, num_run, num_jobs));
        }

        let mut boost_context = BoostContext::new(&tree);
        for _ in 0..NUM_ROUNDS {
            tree.boost_n(&mut boost_context, 2);
            thread::yield_now();
        }
    });

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 0, "the tree is empty");
    assert_eq!(stats.num_spilled_joblets, 0, "nothing is spilled");
    assert_eq!(
        stats.num_free_entries,
        tree.capacity(),
        "every entry is free"
    );
    assert!(
        jobs.into_iter().all(|job| job.num_runs.into_inner() == 2),
        "every job ran once"
    );
}

#[test]
fn single_subtree() {
    check::<Tiny<SingleSubtree, true>>(Tree::new(1));
}

#[test]
fn single_domain() {
    check::<Tiny<SingleDomain, true>>(Tree::new(2));
}

#[test]
fn single_domain_without_deferred_clears() {
    check::<Tiny<SingleDomain, false>>(Tree::new(3));
}

#[test]
fn several_domains() {
    check::<Tiny<MultiDomain, true>>(Tree::with_domains(&[1, 2]));
}
