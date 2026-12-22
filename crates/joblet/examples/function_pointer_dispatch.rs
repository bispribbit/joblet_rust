// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The smallest program: one thread adds jobs, takes them back, and runs them through a function pointer.
//!
//! A tree schedules joblets and runs nothing. A [`Joblet`] only holds one word of state for the tree, so the program
//! brings both the data and the way to run it. Here, a job embeds a joblet next to its own data and a function pointer,
//! which the loop that removes it calls. Read this example first: `vtable_dispatch`, `joblet_as_member` and
//! `tagged_dispatch` only change what a job looks like and how it is run.

#![expect(
    unsafe_code,
    reason = "a tree holds pointers to jobs, and the caller vouches for them"
)]

use core::ptr::NonNull;

use joblet::{Joblet, Priority, ThreadContext, Tree};

const NUM_JOBS: u32 = 1000;

/// The joblet comes first in a `repr(C)` struct, so that a pointer to one converts to a pointer to the other.
#[repr(C)]
struct Job {
    joblet: Joblet,
    run: fn(&mut Self),
    input: u32,
    output: Option<u32>,
}

const fn square(job: &mut Job) {
    job.output = Some(job.input * job.input);
}

fn main() {
    // The tree only stores pointers, so the jobs stay in this vector, which does not grow, until they come back.
    let mut jobs: Vec<_> = (0..NUM_JOBS)
        .map(|input| Job {
            joblet: Joblet::new(),
            run: square,
            input,
            output: None,
        })
        .collect();

    // Four priorities, as many as `Priority` names. One subtree, because there is one thread: it holds 4096 entries.
    let tree: Tree<4> = Tree::new(1).expect("out of memory");

    // Every thread that uses the tree has a context of its own. It caches free entries and remembers where the last
    // removal stopped, so two threads cannot share one.
    let mut context = ThreadContext::new(&tree);

    for job in &mut jobs {
        // A pointer to the whole job, not to its `joblet` field: it has to give access to the job later on.
        let joblet = NonNull::from(job).cast::<Joblet>();

        // SAFETY: the priority is below 4. The job is in no tree yet, and nobody moves, drops or uses it before the loop
        // below got it back. Only this thread uses the tree.
        unsafe { tree.add(&mut context, joblet, Priority::Normal.into()) };
    }

    let mut num_run = 0;

    // A removal may miss while other threads use the tree. There are none, so the first miss means that it is empty.
    while let Some(joblet) = tree.try_remove(&mut context) {
        // SAFETY: only pointers to whole jobs were added, and this one is out of the tree, so nothing else uses it.
        let job = unsafe { joblet.cast::<Job>().as_mut() };

        (job.run)(job);
        num_run += 1;
    }

    // The context keeps some free entries to itself. Return them before looking at the statistics, which do not count
    // them as free until then.
    context.flush();
    let stats = tree.stats();

    println!("ran {num_run} of {NUM_JOBS} jobs");
    println!(
        "the tree holds {} joblets and {} free entries",
        stats.num_total_joblets, stats.num_free_entries
    );

    assert_eq!(num_run, NUM_JOBS, "a job was lost");
    assert!(
        jobs.iter()
            .all(|job| job.output == Some(job.input * job.input)),
        "a job did not run"
    );
}
