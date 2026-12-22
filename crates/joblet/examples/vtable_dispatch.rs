// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Jobs of different types in one tree, run through a trait object.
//!
//! Jobs of different types and sizes can share a tree this way, without a function pointer in each. A joblet is found
//! again through a thin pointer, which has no room for the vtable of a `dyn Trait`. So the job that is in the tree is a
//! small struct of one type, and it owns the trait object. To put structs of different types into one tree instead,
//! tell them apart by a tag: see `tagged_dispatch`. Read `function_pointer_dispatch` first.

#![expect(
    unsafe_code,
    reason = "a tree holds pointers to jobs, and the caller vouches for them"
)]

use core::ptr::NonNull;

use joblet::{Joblet, Priority, ThreadContext, Tree};

const NUM_JOBS_PER_TYPE: u32 = 16;

/// What all the jobs have in common. The tree knows nothing about it.
trait Work {
    fn execute(&mut self);

    /// Returns true if `execute` ran and got the right result.
    fn is_done(&self) -> bool;
}

/// What the tree schedules. The joblet comes first, so that a pointer to one converts to a pointer to the other.
#[repr(C)]
struct Job {
    joblet: Joblet,
    /// In a box, so that every job has the same size and all of them fit in one vector.
    work: Box<dyn Work>,
}

impl Job {
    fn new(work: impl Work + 'static) -> Self {
        Self {
            joblet: Joblet::new(),
            work: Box::new(work),
        }
    }
}

struct SumRange {
    first: u32,
    last: u32,
    sum: Option<u32>,
}

impl Work for SumRange {
    fn execute(&mut self) {
        self.sum = Some((self.first..self.last).sum());
    }

    fn is_done(&self) -> bool {
        let num_values = self.last - self.first;
        self.sum == Some((self.first + self.last - 1) * num_values / 2)
    }
}

struct CountBits {
    value: u64,
    num_bits: Option<u32>,
}

impl Work for CountBits {
    fn execute(&mut self) {
        self.num_bits = Some(self.value.count_ones());
    }

    fn is_done(&self) -> bool {
        self.num_bits == Some(64 - self.value.count_zeros())
    }
}

struct FillBuffer {
    buffer: [u8; 64],
    pattern: u8,
}

impl Work for FillBuffer {
    fn execute(&mut self) {
        self.buffer.fill(self.pattern);
    }

    fn is_done(&self) -> bool {
        self.buffer == [self.pattern; 64]
    }
}

fn main() {
    let sums = (0..NUM_JOBS_PER_TYPE).map(|index| {
        Job::new(SumRange {
            first: index * 100,
            last: index * 100 + 100,
            sum: None,
        })
    });
    let bit_counts = (0..NUM_JOBS_PER_TYPE).map(|index| {
        Job::new(CountBits {
            value: 0x0123_4567_89AB_CDEF >> index,
            num_bits: None,
        })
    });
    let fills = (0..NUM_JOBS_PER_TYPE).map(|index| {
        Job::new(FillBuffer {
            buffer: [0xFF; 64],
            pattern: index as u8,
        })
    });

    // The jobs must not move while they are in the tree, so the vector is complete before the first add.
    let mut jobs: Vec<_> = sums.chain(bit_counts).chain(fills).collect();

    let tree: Tree<4> = Tree::new(1).expect("out of memory");
    let mut context = ThreadContext::new(&tree);

    for job in &mut jobs {
        let joblet = NonNull::from(job).cast::<Joblet>();

        // SAFETY: the priority is below 4. The job is in no tree yet, and nobody moves, drops or uses it before the loop
        // below got it back. Only this thread uses the tree, so the work does not have to be `Send`.
        unsafe { tree.add(&mut context, joblet, Priority::Normal.into()) };
    }

    let mut num_run = 0;

    while let Some(joblet) = tree.try_remove(&mut context) {
        // SAFETY: only pointers to whole jobs were added, and this one is out of the tree, so nothing else uses it.
        let job = unsafe { joblet.cast::<Job>().as_mut() };

        job.work.execute();
        num_run += 1;
    }

    println!("ran {num_run} jobs of three types through one trait");
    println!(
        "a job takes {} bytes besides its work: {} for the joblet and {} for the trait object",
        size_of::<Job>(),
        size_of::<Joblet>(),
        size_of::<Box<dyn Work>>()
    );

    assert_eq!(num_run, jobs.len(), "a job was lost");
    assert!(
        jobs.iter().all(|job| job.work.is_done()),
        "a job did not run"
    );
}
