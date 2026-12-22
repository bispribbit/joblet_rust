// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Picks the instructions of the tree at run time, with `joblet_dispatch` instead of `joblet`.
//!
//! The crate compiles the tree twice, for the baseline of the program and for a higher level of the architecture, and
//! each build has both kinds of trees: with one domain and with several. A tree gets the fastest build that the
//! processor runs, unless the program asks for another one.
//!
//! This runs the same jobs through every build that this processor supports, in both kinds of trees.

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

    // Free entries in a context do not count as free, so return them before looking at the statistics.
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

    // What `Tree::new` takes. The processor is only asked once.
    println!("selected build : {}", Build::selected().name());

    for build in [Build::Fast, Build::Portable] {
        if build.is_supported() {
            run_jobs(build, Layout::SingleDomain(1));
            // One element per domain, with its number of subtrees.
            run_jobs(build, Layout::Domains(&[1]));
        }
    }
}
