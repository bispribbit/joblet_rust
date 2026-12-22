// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Joblets anywhere in a struct, and two of them in the same object.
//!
//! A joblet does not have to come first: the removal steps back over its offset to find the object around it. That
//! leaves the layout of the type alone, and gives one object several handles, here one per phase. Read
//! `function_pointer_dispatch` first.

#![expect(
    unsafe_code,
    reason = "a tree holds pointers to jobs, and the caller vouches for them"
)]

use core::mem::offset_of;
use core::ptr::NonNull;

use joblet::{Joblet, Priority, ThreadContext, Tree};

const NUM_BATCHES: usize = 256;
const NUM_PARTICLES_PER_BATCH: u32 = 1024;

/// A batch with one joblet per phase. They can be anywhere: `offset_of!` finds them in any layout, so there is no need
/// for `repr(C)`.
#[derive(Default)]
struct ParticleBatch {
    num_simulated: u32,
    is_uploaded: bool,
    simulate_handle: Joblet,
    upload_handle: Joblet,
}

/// The joblets of a [`ParticleBatch`].
#[derive(Clone, Copy)]
enum Handle {
    Simulate,
    Upload,
}

impl Handle {
    const fn offset(self) -> usize {
        match self {
            Self::Simulate => offset_of!(ParticleBatch, simulate_handle),
            Self::Upload => offset_of!(ParticleBatch, upload_handle),
        }
    }
}

fn main() {
    let mut batches: Vec<_> = (0..NUM_BATCHES).map(|_| ParticleBatch::default()).collect();

    let tree: Tree<4> = Tree::new(1).expect("out of memory");
    let mut context = ThreadContext::new(&tree);

    // Adds one handle of every batch, and runs the batches as they come back. A joblet does not know which handle it is,
    // so a phase drains the tree before the next one adds the other handles. Phases that overlap can tell the handles
    // apart with a tag, see `tagged_dispatch`.
    let mut run_phase = |handle: Handle, run: fn(&mut ParticleBatch)| {
        for batch in &mut batches {
            let batch = NonNull::from(batch);

            // SAFETY: the offset is the one of a joblet in the batch. The pointer keeps its access to the whole batch,
            // which a pointer made from a reference to the field would not have.
            let joblet = unsafe { batch.byte_add(handle.offset()).cast::<Joblet>() };

            // SAFETY: the priority is below 4. The joblet is in no tree, and nobody moves, drops or uses the batch
            // before the loop below got it back. Only this thread uses the tree.
            unsafe { tree.add(&mut context, joblet, Priority::Normal.into()) };
        }

        let mut num_run = 0;

        while let Some(joblet) = tree.try_remove(&mut context) {
            // SAFETY: the tree was empty before this phase, so this is the joblet of this handle in a batch, and the
            // way back is the one we came. Each batch is in the tree once, so nothing else uses this one.
            let batch = unsafe {
                joblet
                    .byte_sub(handle.offset())
                    .cast::<ParticleBatch>()
                    .as_mut()
            };

            run(batch);
            num_run += 1;
        }

        num_run
    };

    // Phase 1: only the simulate handles go into the tree.
    let num_simulate_jobs = run_phase(Handle::Simulate, |batch| {
        batch.num_simulated += NUM_PARTICLES_PER_BATCH;
    });
    // Phase 2: the same batches again, through their upload handles.
    let num_upload_jobs = run_phase(Handle::Upload, |batch| {
        batch.is_uploaded = batch.num_simulated == NUM_PARTICLES_PER_BATCH;
    });

    println!(
        "ran {num_simulate_jobs} simulate jobs and {num_upload_jobs} upload jobs over {NUM_BATCHES} batches"
    );
    println!(
        "the upload handle is {} bytes into a batch, and a removal steps back over them",
        Handle::Upload.offset()
    );

    assert_eq!(num_simulate_jobs, NUM_BATCHES, "a simulate job was lost");
    assert_eq!(num_upload_jobs, NUM_BATCHES, "an upload job was lost");
    assert!(
        batches
            .iter()
            .all(|batch| batch.num_simulated == NUM_PARTICLES_PER_BATCH && batch.is_uploaded),
        "a batch missed a phase"
    );
}
