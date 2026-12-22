// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Two trees with different compile-time settings in one program.
//!
//! The settings are the second parameter of a [`Tree`]. [`tree_settings!`] declares a type with the few that change, and
//! the others keep their defaults. They are part of the types of the tree and of its contexts, so a context of one tree
//! does not even compile with the other. Here, independent jobs go through a tree with the defaults, and a chain of
//! steps, each of which adds the next, through a tree of its own.

#![expect(
    unsafe_code,
    reason = "a tree holds pointers to jobs, and the caller vouches for them"
)]

use core::ptr::NonNull;

use joblet::{
    ContextValidation, DefaultSettings, Joblet, Priority, ThreadContext, Tree, TreeSettings,
    TreeStats, tree_settings,
};

const NUM_JOBS: u32 = 1000;
const NUM_STEPS: usize = 1000;

tree_settings! {
    struct ChainSettings {
        // The tree of a serial chain is empty most of the time. Workers that poll it, and never park, would keep
        // running into the bit that the default leaves behind. This clears it as soon as the leaf is empty. Keep the
        // default when idle workers park.
        const DEFER_CACHED_LEAF_CLEAR: bool = false;

        // Leaves out the check of the context in every call.
        //
        // SAFETY: there is one tree with these settings, in `main`, so every context of this type is bound to it.
        const CONTEXT_VALIDATION: ContextValidation = unsafe { ContextValidation::unchecked() };
    }
}

// What the declaration leaves out keeps its default.
const _: () = assert!(
    ChainSettings::SPLIT_DRAIN == DefaultSettings::SPLIT_DRAIN
        && ChainSettings::RELAXED_PRIORITY_WALK == DefaultSettings::RELAXED_PRIORITY_WALK,
    "only two settings change"
);

type JobTree = Tree<4>;
type ChainTree = Tree<4, ChainSettings>;

/// The joblet comes first, so that a pointer to one converts to a pointer to the other.
#[repr(C)]
struct Job {
    joblet: Joblet,
    input: u32,
    output: Option<u32>,
}

/// A link of the chain, which adds the next one when it runs.
#[repr(C)]
struct Step {
    joblet: Joblet,
    index: usize,
}

/// A hash that depends on the order of the steps.
const fn fold(value: u64, index: usize) -> u64 {
    value.wrapping_mul(31).wrapping_add(index as u64 + 1)
}

fn print_settings<S: TreeSettings>(name: &str) {
    println!(
        "{name}: DEFER_CACHED_LEAF_CLEAR = {}, CONTEXT_VALIDATION = {:?}",
        S::DEFER_CACHED_LEAF_CLEAR,
        S::CONTEXT_VALIDATION
    );
}

/// Runs independent jobs, and returns how many ran.
fn run_jobs(tree: &JobTree, jobs: &mut [Job]) -> u32 {
    let mut context = ThreadContext::new(tree);

    for job in jobs {
        let joblet = NonNull::from(job).cast::<Joblet>();

        // SAFETY: the priority is below 4. The job is in no tree yet, and nobody moves, drops or uses it before the loop
        // below got it back. Only this thread uses the tree.
        unsafe { tree.add(&mut context, joblet, Priority::Normal.into()) };
    }

    let mut num_run = 0;

    while let Some(joblet) = tree.try_remove(&mut context) {
        // SAFETY: only pointers to whole jobs are added to this tree, and this one is out of it.
        let job = unsafe { joblet.cast::<Job>().as_mut() };

        job.output = Some(job.input * job.input);
        num_run += 1;
    }

    num_run
}

/// Runs a chain of steps, and returns how many ran and the hash of their order.
fn run_chain(tree: &ChainTree) -> (usize, u64) {
    let steps: Vec<_> = (0..NUM_STEPS)
        .map(|index| Step {
            joblet: Joblet::new(),
            index,
        })
        .collect();

    // A thread that uses two trees needs a context for each.
    let mut context = ThreadContext::new(tree);

    let add_step = |context: &mut ThreadContext<'_, 4, ChainSettings>, index: usize| {
        if let Some(step) = steps.get(index) {
            // Nobody writes to a step, so a pointer made from a shared reference is enough.
            let joblet = NonNull::from(step).cast::<Joblet>();

            // SAFETY: the priority is below 4, and `steps` does not change until the chain is done. Each step is added
            // once, by the one before it. Only this thread uses the tree.
            unsafe { tree.add(context, joblet, Priority::Normal.into()) };
        }
    };

    add_step(&mut context, 0);

    let mut num_run = 0;
    let mut hash = 0;

    while let Some(joblet) = tree.try_remove(&mut context) {
        // SAFETY: only pointers to whole steps are added to this tree, and nobody writes to a step.
        let step = unsafe { joblet.cast::<Step>().as_ref() };

        hash = fold(hash, step.index);
        num_run += 1;

        add_step(&mut context, step.index + 1);
    }

    (num_run, hash)
}

fn main() {
    print_settings::<DefaultSettings>("job tree  ");
    print_settings::<ChainSettings>("chain tree");

    let mut jobs: Vec<_> = (0..NUM_JOBS)
        .map(|input| Job {
            joblet: Joblet::new(),
            input,
            output: None,
        })
        .collect();

    let job_tree = JobTree::new(1).expect("out of memory");
    let chain_tree = ChainTree::new(1).expect("out of memory");

    // The settings change how a tree works inside. Its methods stay the same.
    let num_jobs_run = run_jobs(&job_tree, &mut jobs);
    let (num_steps_run, hash) = run_chain(&chain_tree);

    // The statistics have the same type whatever the settings are.
    let stats: [TreeStats<4>; 2] = [job_tree.stats(), chain_tree.stats()];

    println!("ran {num_jobs_run} of {NUM_JOBS} jobs and {num_steps_run} of {NUM_STEPS} steps");

    assert_eq!(num_jobs_run, NUM_JOBS, "a job was lost");
    assert!(
        jobs.iter()
            .all(|job| job.output == Some(job.input * job.input)),
        "a job did not run"
    );
    assert_eq!(num_steps_run, NUM_STEPS, "the chain broke");
    assert_eq!(
        hash,
        (0..NUM_STEPS).fold(0, fold),
        "the steps ran out of order"
    );
    assert!(
        stats.iter().all(|stats| stats.num_total_joblets == 0),
        "a joblet is still in a tree"
    );
}
