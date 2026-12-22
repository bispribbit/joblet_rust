// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `test_joblet_dispatch.cpp`.

#![expect(
    unsafe_code,
    reason = "the tree holds pointers to jobs that it does not own"
)]
#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::missing_assert_message,
    clippy::unwrap_used,
    reason = "test helpers, like the #[test] functions that these lints leave alone: a panic fails the test"
)]

use core::ptr::NonNull;
use core::sync::atomic::{AtomicU32, Ordering};
use std::thread;

use joblet::{Joblet, Priority};
use joblet_dispatch::{
    ALL_PRIORITIES_MASK, BoostContext, Build, CpuFeatures, Layout, NUM_PRIORITIES, ThreadContext,
    Tree,
};

const BUILDS: [Build; 2] = [Build::Portable, Build::Fast];

#[repr(C)]
struct Job {
    joblet: Joblet,
    priority: u32,
    count: AtomicU32,
}

impl Job {
    const fn new(priority: u32) -> Self {
        Self {
            joblet: Joblet::new(),
            priority,
            count: AtomicU32::new(0),
        }
    }

    /// The pointer comes from the whole job, so that it can become one again.
    fn joblet(&self) -> NonNull<Joblet> {
        NonNull::from(self).cast()
    }

    fn count(&self) -> u32 {
        self.count.load(Ordering::Relaxed)
    }
}

/// Counts a run of the job of a removed joblet, and returns its priority.
fn run(joblet: NonNull<Joblet>) -> u32 {
    // SAFETY: every joblet of these tests is the first field of a `Job` that outlives the tree.
    let job = unsafe { joblet.cast::<Job>().as_ref() };
    job.count.fetch_add(1, Ordering::Relaxed);
    job.priority
}

fn add(tree: &Tree, context: &mut ThreadContext<'_>, job: &Job) {
    // SAFETY: the jobs of these tests outlive the tree, and are added once.
    unsafe { tree.add(context, job.joblet(), job.priority) };
}

fn jobs_of_mixed_priorities(num_jobs: u32) -> Vec<Job> {
    (0..num_jobs)
        .map(|index| Job::new(index % NUM_PRIORITIES as u32))
        .collect()
}

fn supported_builds() -> impl Iterator<Item = Build> {
    BUILDS.into_iter().filter(|build| build.is_supported())
}

fn add_then_remove(
    tree: &Tree,
    context: &mut ThreadContext<'_>,
    own_jobs: &[Job],
    num_completed: &AtomicU32,
    num_jobs: u32,
) {
    for job in own_jobs {
        add(tree, context, job);
    }

    while num_completed.load(Ordering::Acquire) < num_jobs {
        if let Some(joblet) = tree.try_remove(context) {
            run(joblet);
            num_completed.fetch_add(1, Ordering::Release);
        }
    }
}

/// Every thread adds to its own subtree and then removes until all the jobs ran, so fast threads steal from slow ones.
fn run_multithreaded_add_and_remove(layout: Layout<'_>, num_threads: u32) {
    const NUM_JOBS_PER_THREAD: u32 = if cfg!(miri) { 20 } else { 1000 };

    for build in supported_builds() {
        let num_jobs = num_threads * NUM_JOBS_PER_THREAD;
        let jobs: Vec<Job> = (0..num_jobs)
            .map(|index| Job::new((index % NUM_JOBS_PER_THREAD) % NUM_PRIORITIES as u32))
            .collect();
        let tree = Tree::with_build(build, layout).unwrap();
        let num_completed = AtomicU32::new(0);

        thread::scope(|scope| {
            for (thread_index, own_jobs) in (0_u32..).zip(jobs.chunks(NUM_JOBS_PER_THREAD as usize))
            {
                let tree = &tree;
                let num_completed = &num_completed;

                scope.spawn(move || {
                    let mut context = ThreadContext::with_subtree(tree, thread_index);
                    add_then_remove(tree, &mut context, own_jobs, num_completed, num_jobs);
                });
            }
        });

        assert_eq!(num_completed.into_inner(), num_jobs);
        assert!(jobs.iter().all(|job| job.count() == 1));
        assert_eq!(tree.stats().num_total_joblets, 0);
    }
}

#[test]
fn selection_matches_the_cpu_features() {
    let cpu = CpuFeatures::detect();

    assert_eq!(Build::Portable.name(), "portable");
    assert_eq!(Build::Fast.name(), "fast");

    // The portable build has to run on every processor.
    assert!(Build::Portable.is_supported());
    assert!(cpu.has(Build::Portable.required_features()));

    // The choice made on the first call is the one for the detected features.
    assert_eq!(Build::selected(), Build::select(cpu));
    assert!(Build::selected().is_supported());
    assert_eq!(
        Build::Fast.is_supported(),
        cpu.has(Build::Fast.required_features())
    );

    // A processor without any of the features falls back to the portable build when the fast one needs some.
    if Build::Fast.required_features() != CpuFeatures::default() {
        assert!(!CpuFeatures::default().has(Build::Fast.required_features()));
        assert_eq!(Build::select(CpuFeatures::default()), Build::Portable);
    }

    // A processor with all of them takes the fast one.
    let full_cpu = CpuFeatures {
        arm_lse: true,
        arm_rcpc: true,
        x86_64_v3: true,
    };
    assert!(full_cpu.has(Build::Fast.required_features()));
    assert_eq!(Build::select(full_cpu), Build::Fast);
}

#[test]
fn a_tree_has_the_selected_build() {
    for layout in [Layout::SingleDomain(1), Layout::MultiDomain(1)] {
        assert_eq!(Tree::new(layout).unwrap().build(), Build::selected());
        assert_eq!(
            Tree::with_build(Build::Portable, layout).unwrap().build(),
            Build::Portable
        );
        // Both kinds of trees of a build need the same features.
        assert_eq!(
            Tree::with_build(Build::Fast, layout).is_some(),
            Build::Fast.is_supported()
        );
    }
}

#[test]
fn invalid_layouts_are_refused() {
    for build in supported_builds() {
        for layout in [
            // No subtree, or more than the kind of tree has room for.
            Layout::SingleDomain(0),
            Layout::SingleDomain(65),
            Layout::MultiDomain(0),
            Layout::MultiDomain(4097),
            // No domain, a domain with no subtree or with more than 64, and more than 64 domains.
            Layout::Domains(&[]),
            Layout::Domains(&[2, 0]),
            Layout::Domains(&[2, 65]),
            Layout::Domains(&[1; 65]),
        ] {
            assert!(Tree::with_build(build, layout).is_none(), "{layout:?}");
        }

        // Miri takes minutes to allocate these.
        if !cfg!(miri) {
            assert!(Tree::with_build(build, Layout::SingleDomain(64)).is_some());
            assert!(Tree::with_build(build, Layout::MultiDomain(65)).is_some());
        }
    }
}

#[test]
#[should_panic(expected = "the context is bound to another tree")]
fn a_context_of_another_tree_is_refused() {
    let tree = Tree::new(Layout::SingleDomain(1)).unwrap();
    let other_tree = Tree::new(Layout::SingleDomain(1)).unwrap();

    other_tree.try_remove(&mut ThreadContext::new(&tree));
}

fn for_each_tree_of_one_subtree(test: impl Fn(&Tree)) {
    for build in supported_builds() {
        for layout in [Layout::SingleDomain(1), Layout::MultiDomain(1)] {
            let tree = Tree::with_build(build, layout).unwrap();
            test(&tree);
            assert_eq!(tree.stats().num_total_joblets, 0);

            // The last removals may leave a trace of their work, which a miss clears.
            assert_eq!(tree.try_remove(&mut ThreadContext::new(&tree)), None);
            assert!(tree.is_empty());
        }
    }
}

#[test]
fn removals_follow_the_priorities() {
    for_each_tree_of_one_subtree(|tree| {
        let jobs = jobs_of_mixed_priorities(128);
        let mut context = ThreadContext::with_subtree(tree, 0);

        for job in &jobs {
            add(tree, &mut context, job);
        }

        assert!(tree.contains(ALL_PRIORITIES_MASK));
        assert!(tree.contains_below(Priority::Low as u32));
        assert!(!tree.contains_below(Priority::Realtime as u32));

        let mut last_priority = 0;
        while let Some(joblet) = tree.try_remove(&mut context) {
            let priority = run(joblet);
            assert!(priority >= last_priority);
            last_priority = priority;
        }

        assert!(jobs.iter().all(|job| job.count() == 1));
        context.flush();
    });
}

#[test]
fn batches_and_masked_removals() {
    const BATCH_SIZE: usize = 32;

    for_each_tree_of_one_subtree(|tree| {
        let high_jobs = [const { Job::new(Priority::High as u32) }; BATCH_SIZE];
        let low_jobs = [const { Job::new(Priority::Low as u32) }; BATCH_SIZE];
        let mut context = ThreadContext::new(tree);

        // SAFETY: the jobs outlive the tree's use of them: the test removes them all.
        unsafe {
            tree.add_batch(
                &mut context,
                &high_jobs.each_ref().map(Job::joblet),
                Priority::High as u32,
            );
        }
        // SAFETY: as above.
        unsafe {
            tree.add_batch(
                &mut context,
                &low_jobs.each_ref().map(Job::joblet),
                Priority::Low as u32,
            );
        }

        // Only the low priority goes, while the high one stays.
        let low_mask = 1 << Priority::Low as u32;
        while let Some(joblet) = tree.try_remove_masked(&mut context, low_mask, u64::MAX) {
            assert_eq!(run(joblet), Priority::Low as u32);
        }
        assert!(low_jobs.iter().all(|job| job.count() == 1));
        assert!(high_jobs.iter().all(|job| job.count() == 0));

        assert_eq!(
            tree.try_remove_final(&mut context, low_mask, u64::MAX),
            None
        );

        // The high priority is left.
        while let Some(joblet) = tree.try_remove(&mut context) {
            assert_eq!(run(joblet), Priority::High as u32);
        }
        assert!(high_jobs.iter().all(|job| job.count() == 1));
        context.flush();
    });
}

#[test]
fn a_boost_raises_waiting_work() {
    for_each_tree_of_one_subtree(|tree| {
        let high_job = Job::new(Priority::High as u32);
        let low_job = Job::new(Priority::Low as u32);
        let mut context = ThreadContext::with_subtree(tree, 0);
        let mut boost_context = BoostContext::new(tree);

        add(tree, &mut context, &high_job);
        add(tree, &mut context, &low_job);

        // Raises the low priority joblet to normal. The high priority one has nothing more important before it.
        assert_eq!(tree.boost_n(&mut boost_context, 4), 1);

        // So a removal that only looks at the normal priority finds it.
        let normal_mask = 1 << Priority::Normal as u32;
        assert_eq!(
            tree.try_remove_masked(&mut context, normal_mask, u64::MAX),
            Some(low_job.joblet())
        );
        assert_eq!(tree.try_remove(&mut context), Some(high_job.joblet()));
        context.flush();
    });
}

#[test]
fn a_tree_of_domains_keeps_its_layout_and_steals_across_domains() {
    for build in supported_builds() {
        // Domain 0 has subtrees 0 and 1, and domain 1 has 2 to 4.
        let jobs = jobs_of_mixed_priorities(64);
        let tree = Tree::with_build(build, Layout::Domains(&[2, 3])).unwrap();
        let mut owner = ThreadContext::with_subtree(&tree, 4);
        let mut thief = ThreadContext::with_subtree(&tree, 0);
        assert_eq!(owner.subtree_index(), 4);

        for job in &jobs {
            add(&tree, &mut owner, job);
        }

        // The steal mask has one bit per domain here: a thief that may only steal from domain 0 does not see the work
        // in domain 1.
        assert_eq!(
            tree.try_remove_masked(&mut thief, ALL_PRIORITIES_MASK, 1 << 0),
            None
        );

        // With domain 1 in its mask, the thief gets all of it, in the order of the priorities.
        let mut last_priority = 0;
        while let Some(joblet) = tree.try_remove_masked(&mut thief, ALL_PRIORITIES_MASK, 1 << 1) {
            let priority = run(joblet);
            assert!(priority >= last_priority);
            last_priority = priority;
        }

        assert!(jobs.iter().all(|job| job.count() == 1));
        owner.flush();
        thief.flush();
        assert_eq!(tree.stats().num_total_joblets, 0);
    }
}

#[test]
fn multithreaded_add_and_remove() {
    run_multithreaded_add_and_remove(Layout::SingleDomain(4), 4);
}

#[test]
fn multithreaded_add_and_remove_across_domains() {
    // Two domains of two subtrees, with one thread per subtree, so that threads also steal from the other domain.
    run_multithreaded_add_and_remove(Layout::Domains(&[2, 2]), 4);
}
