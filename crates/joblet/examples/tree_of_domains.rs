// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! A tree for more than 64 workers, or for a machine with several clusters of cores.
//!
//! The default tree has one root and at most 64 subtrees. With the topology [`MultiDomain`], a tree has up to 64 domains
//! of up to 64 subtrees. Map a domain to the cores that share a cache: the subtrees of a domain follow each other, so pin
//! the threads of a cluster to consecutive worker indices. A steal mask has one bit per domain then, not per subtree.
//!
//! Work that comes and goes in a cluster then only changes the masks of its domain. The root, which all threads share,
//! changes when a whole domain gets its first work or runs out of it. On a machine with one cluster and up to 64
//! threads, stay with the default topology.
//!
//! One thread plays all the workers, so that the output is always the same. Read `steal_order` first.

#![expect(
    unsafe_code,
    reason = "a tree holds pointers to jobs, and the caller vouches for them"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "a worker is an index below NUM_WORKERS"
)]

use core::ptr::NonNull;

use joblet::{DefaultSettings, Joblet, MultiDomain, Priority, ThreadContext, Tree, tree_settings};

/// A made-up machine for 72 workers: four clusters of 16 threads and one of 8.
///
/// A domain has from 1 to 64 subtrees, so split a larger cluster in two.
const DOMAIN_SIZES: [u32; 5] = [16, 16, 16, 16, 8];
const NUM_WORKERS: u32 = 72;

tree_settings! {
    struct DomainSettings {
        type Topology = MultiDomain;
    }
}

type DomainTree = Tree<4, DomainSettings>;
type Context<'tree> = ThreadContext<'tree, 4, DomainSettings>;

/// The joblet comes first, so that a pointer to one converts to a pointer to the other.
#[repr(C)]
struct Job {
    joblet: Joblet,
    owner: u32,
    priority: Priority,
}

/// A tree that owns boxed jobs. Nothing else gets into it, which makes these methods safe to call.
struct JobTree(DomainTree);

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

    /// Takes the next job. The worker looks in its own subtree first.
    fn try_remove(&self, context: &mut Context<'_>) -> Option<Box<Job>> {
        let joblet = self.0.try_remove(context)?;

        // SAFETY: `add` is the only way into the tree, so this is a leaked box, and a joblet comes back once.
        Some(unsafe { Box::from_raw(joblet.cast::<Job>().as_ptr()) })
    }

    /// Takes the next job, and only steals from the domains in `steal_mask`, where bit N is domain N and not subtree N.
    ///
    /// The worker looks in its own subtree first, whatever the mask is.
    fn try_remove_from(&self, context: &mut Context<'_>, steal_mask: u64) -> Option<Box<Job>> {
        // A masked removal may miss on a trace of work that is gone, and this one tries again when it does.
        let joblet =
            self.0
                .try_remove_final(context, DomainTree::ALL_PRIORITIES_MASK, steal_mask)?;

        // SAFETY: as above.
        Some(unsafe { Box::from_raw(joblet.cast::<Job>().as_ptr()) })
    }

    /// Checks who added the job that `worker` took, and at which priority.
    fn check(&self, worker: u32, job: Option<Box<Job>>, owner: u32, priority: Priority) {
        let job = job.expect("the worker missed a job");

        println!(
            "  worker {worker} (domain {}) takes a {:?} job of worker {} (domain {})",
            self.0.domain_index_of(worker),
            job.priority,
            job.owner,
            self.0.domain_index_of(job.owner)
        );
        assert_eq!(
            (job.owner, job.priority),
            (owner, priority),
            "the worker took another job first"
        );
    }
}

fn main() {
    println!(
        "The default tree has up to {} subtrees, and a tree of domains up to {}.",
        Tree::<4, DefaultSettings>::MAX_SUBTREES,
        DomainTree::MAX_SUBTREES
    );

    let tree = JobTree(Tree::with_domains(&DOMAIN_SIZES).expect("out of memory"));

    assert_eq!(tree.0.num_subtrees(), NUM_WORKERS, "one subtree per worker");
    assert_eq!(tree.0.num_domains(), 5, "one domain per cluster");
    assert_eq!(tree.0.domain_size(4), 8, "the last cluster is smaller");

    let mut contexts: Vec<_> = (0..NUM_WORKERS)
        .map(|worker| ThreadContext::with_subtree(&tree.0, worker))
        .collect();

    // Every worker has a subtree of its own, so all of them find their own job.
    for worker in 0..NUM_WORKERS {
        tree.add(&mut contexts, worker, Priority::Normal);
    }

    for (worker, context) in (0..).zip(&mut contexts) {
        let job = tree
            .try_remove(context)
            .expect("the worker missed its own job");
        assert_eq!(job.owner, worker, "the worker took the job of another one");
    }

    println!("72 workers in 5 domains each took back their own job.");

    let own_domain = 1 << tree.0.domain_index_of(0);

    println!(
        "Worker 0 has nothing of its own. Worker 9 in its domain and worker 40 in domain 2 hold a job."
    );
    // Both jobs have the same priority, so the steal mask decides: the one in the own domain comes first.
    tree.add(&mut contexts, 9, Priority::Low);
    tree.add(&mut contexts, 40, Priority::Low);

    let job = tree.try_remove_from(&mut contexts[0], own_domain);
    tree.check(0, job, 9, Priority::Low);

    // The own domain is empty now. Only the wider mask gets worker 0 to the job of domain 2.
    assert!(
        tree.try_remove_from(&mut contexts[0], own_domain).is_none(),
        "worker 0 took work from outside of its domain"
    );

    println!("Worker 0 misses in its own domain, and widens its mask to every domain.");
    let every_domain = DomainTree::ALL_SUBTREES_MASK;
    let job = tree.try_remove_from(&mut contexts[0], every_domain);
    tree.check(0, job, 40, Priority::Low);

    // The priority wins over the steal mask, and over the work of its own.
    println!("Worker 0 holds low work, and a realtime job arrives in domain 4.");
    tree.add(&mut contexts, 0, Priority::Low);
    tree.add(&mut contexts, 0, Priority::Low);
    tree.add(&mut contexts, 70, Priority::Realtime);

    for (owner, priority) in [
        (70, Priority::Realtime),
        (0, Priority::Low),
        (0, Priority::Low),
    ] {
        let job = tree.try_remove_from(&mut contexts[0], own_domain);
        tree.check(0, job, owner, priority);
    }

    assert_eq!(
        tree.0.stats().num_total_joblets,
        0,
        "a job is still in the tree"
    );
    println!("Done: every job ran, and worker 0 stole in its own domain first.");
}
