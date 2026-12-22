// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Jobs of three types, told apart by the tag that the tree carries along with each of them.
//!
//! With [`JobletPtr`] as the handle of a tree, every joblet has a tag of three bits from the add to the removal. Here it
//! says what the type of the job is, so a job is its joblet and its data, without a function pointer or a trait object.
//! The tag takes no memory: it rides in the low bits of the pointer in an entry, and in the state word of a joblet on a
//! spill list. More jobs than the tree has entries show that it survives the spill lists. Read
//! `function_pointer_dispatch` and `tree_settings` first.

#![expect(
    unsafe_code,
    reason = "a tree holds pointers to jobs, and the caller vouches for them"
)]

use core::ptr::NonNull;

use joblet::{Joblet, JobletPtr, MAX_TAG, ThreadContext, Tree, tree_settings};

const NUM_PRIORITIES: usize = 4;

/// Three times this many jobs do not fit in one subtree of 4096 entries.
const NUM_JOBS_PER_KIND: u32 = 2000;
const NUM_JOBS: u32 = 3 * NUM_JOBS_PER_KIND;

// Adds take a `JobletPtr` with this setting, and removals return one, instead of a pointer to the joblet.
tree_settings! {
    struct TaggedSettings {
        type Handle = JobletPtr;
    }
}

type TaggedTree = Tree<NUM_PRIORITIES, TaggedSettings>;

/// The type of a job, as a tag. Three bits are enough for eight of them.
#[derive(Clone, Copy)]
enum Kind {
    Integrate,
    Mix,
    Count,
}

impl Kind {
    const ALL: [Self; 3] = [Self::Integrate, Self::Mix, Self::Count];

    fn from_tag(tag: u32) -> Option<Self> {
        Self::ALL.get(tag as usize).copied()
    }
}

const _: () = assert!(
    Kind::ALL.len() <= MAX_TAG as usize + 1,
    "every kind has to fit in a tag"
);

// Every job has its joblet first, so that a pointer to one converts to a pointer to the other.

#[repr(C)]
#[derive(Default)]
struct IntegrateJob {
    joblet: Joblet,
    position: f32,
    velocity: f32,
}

#[repr(C)]
#[derive(Default)]
struct MixJob {
    joblet: Joblet,
    left: u32,
    right: u32,
    mixed: u32,
}

#[repr(C)]
#[derive(Default)]
struct CountJob {
    joblet: Joblet,
    num_runs: u32,
}

/// Runs a job.
///
/// # Safety
/// `job` must point to a whole job, of the type that its tag stands for, and nothing else may use that job.
unsafe fn dispatch(job: JobletPtr) {
    let kind = Kind::from_tag(job.tag()).expect("every tag is a kind");
    let joblet = job.joblet();

    // SAFETY: the caller vouches for the type and for the access.
    unsafe {
        match kind {
            Kind::Integrate => {
                let job = joblet.cast::<IntegrateJob>().as_mut();
                job.position += job.velocity;
            }
            Kind::Mix => {
                let job = joblet.cast::<MixJob>().as_mut();
                job.mixed = u32::midpoint(job.left, job.right);
            }
            Kind::Count => joblet.cast::<CountJob>().as_mut().num_runs += 1,
        }
    }
}

fn main() {
    let mut integrate_jobs: Vec<_> = (0..NUM_JOBS_PER_KIND)
        .map(|index| IntegrateJob {
            position: index as f32,
            velocity: 1.0,
            ..Default::default()
        })
        .collect();
    let mut mix_jobs: Vec<_> = (0..NUM_JOBS_PER_KIND)
        .map(|index| MixJob {
            left: index,
            right: index + 2,
            ..Default::default()
        })
        .collect();
    let mut count_jobs: Vec<_> = (0..NUM_JOBS_PER_KIND)
        .map(|_| CountJob::default())
        .collect();

    let tree = TaggedTree::new(1).expect("out of memory");
    let mut context = ThreadContext::new(&tree);

    let jobs = integrate_jobs
        .iter_mut()
        .zip(&mut mix_jobs)
        .zip(&mut count_jobs);

    for (index, ((integrate_job, mix_job), count_job)) in (0..).zip(jobs) {
        // Each joblet goes in together with its tag. There is no default tag, so the compiler finds an add without one.
        let tagged_jobs = [
            JobletPtr::new(NonNull::from(integrate_job).cast(), Kind::Integrate as u32),
            JobletPtr::new(NonNull::from(mix_job).cast(), Kind::Mix as u32),
            JobletPtr::new(NonNull::from(count_job).cast(), Kind::Count as u32),
        ];

        for job in tagged_jobs {
            // SAFETY: the priority is in range. The job is in no tree yet, and nobody moves, drops or uses it before the
            // loop below got it back. Only this thread uses the tree.
            unsafe { tree.add(&mut context, job, index % NUM_PRIORITIES as u32) };
        }
    }

    // Before the removals, which empty the spill lists.
    let num_spilled = tree.stats().num_spilled_joblets;
    let mut num_run = 0;

    while let Some(job) = tree.try_remove(&mut context) {
        // SAFETY: every job was added with the tag of its type, and this one is out of the tree.
        unsafe { dispatch(job) };
        num_run += 1;
    }

    context.flush();
    let stats = tree.stats();

    println!(
        "added {NUM_JOBS} jobs of 3 kinds to a tree of {} entries, {num_spilled} of them spilled",
        tree.capacity()
    );
    println!("ran {num_run} jobs by their tags");
    println!(
        "the tree holds {} joblets and {} free entries",
        stats.num_total_joblets, stats.num_free_entries
    );

    assert_ne!(num_spilled, 0, "the jobs were meant to overflow the tree");
    assert_eq!(num_run, NUM_JOBS, "a job was lost");
    assert_eq!(stats.num_total_joblets, 0, "a job is still in the tree");

    for (index, job) in (1..).zip(&integrate_jobs) {
        // Both are small whole numbers, so there is no rounding to allow for.
        assert_eq!(
            job.position.to_bits(),
            (index as f32).to_bits(),
            "wrong position"
        );
    }

    assert!(
        (1..).zip(&mix_jobs).all(|(mixed, job)| job.mixed == mixed),
        "a mix job got a wrong result"
    );
    assert!(
        count_jobs.iter().all(|job| job.num_runs == 1),
        "a count job did not run once"
    );
}
