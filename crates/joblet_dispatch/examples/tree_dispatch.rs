// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Picks the instructions of the tree at run time, with `joblet_dispatch` instead of `joblet`.
//!
//! Runs the same jobs through every build that this processor supports, in a tree of one domain and in one of several.

#![expect(
    unsafe_code,
    reason = "the tree holds pointers to jobs that it does not own"
)]
#![expect(clippy::print_stdout, reason = "an example shows what it does")]

use core::cell::Cell;
use core::ptr::NonNull;

use joblet::Joblet;
use joblet_dispatch::{Build, CpuFeatures, Layout, NUM_PRIORITIES, ThreadContext, Tree};

const NUM_JOBS: u32 = 1000;

/// A unit of work, with its joblet first so that a pointer to one is a pointer to the other.
#[repr(C)]
struct Job {
    joblet: Joblet,
    priority: u32,
    has_run: Cell<bool>,
}

fn run_jobs(build: Build, layout: Layout<'_>) {
    let jobs: Vec<Job> = (0..NUM_JOBS)
        .map(|index| Job {
            joblet: Joblet::new(),
            priority: index % NUM_PRIORITIES as u32,
            has_run: Cell::new(false),
        })
        .collect();

    let tree = Tree::with_build(build, layout).expect("the processor runs the build");
    let mut context = ThreadContext::with_subtree(&tree, 0);

    for job in &jobs {
        // The pointer comes from the whole job, so that it can become one again.
        let joblet: NonNull<Joblet> = NonNull::from(job).cast();

        // SAFETY: the jobs outlive the loop below that removes them all, on this thread, and are added once.
        unsafe { tree.add(&mut context, joblet, job.priority) };
    }

    // One thread on one subtree gets the jobs strictly in the order of their priorities.
    let mut last_priority = 0;

    while let Some(joblet) = tree.try_remove(&mut context) {
        // SAFETY: every joblet of this tree is the first field of a job.
        let job = unsafe { joblet.cast::<Job>().as_ref() };

        assert!(job.priority >= last_priority, "out of order");
        last_priority = job.priority;
        job.has_run.set(true);
    }

    context.flush();
    assert!(jobs.iter().all(|job| job.has_run.get()), "a job is lost");
    assert_eq!(tree.stats().num_total_joblets, 0, "the tree is empty");

    println!(
        "{}, {layout:?}: ran {NUM_JOBS} jobs in priority order",
        build.name()
    );
}

fn main() {
    println!("this processor : {:?}", CpuFeatures::detect());

    for build in [Build::Fast, Build::Portable] {
        println!(
            "{:<8} needs : {:?}",
            build.name(),
            build.required_features()
        );
    }

    println!("selected build : {}", Build::selected().name());

    for build in [Build::Fast, Build::Portable] {
        if build.is_supported() {
            run_jobs(build, Layout::SingleDomain(1));
            run_jobs(build, Layout::Domains(&[1]));
        }
    }
}
