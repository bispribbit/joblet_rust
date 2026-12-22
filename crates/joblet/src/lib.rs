// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Joblet is a lock-free, strict-priority work tree for job schedulers.
//!
//! This is a native Rust port of the C++ library [joblet](https://github.com/nfrechette/joblet) by Nicholas
//! Frechette and contributors. It keeps the algorithm, the memory orders, the node layout and the shape of the
//! hot paths of the original, and measures the same speed.
//!
//! A [`Tree`] holds pointers to [`Joblet`]s, small intrusive nodes embedded in your jobs. Every worker thread owns
//! a [`ThreadContext`] bound to a *home subtree*: it adds to that subtree and drains it first, and steals from the
//! other subtrees when it is empty. Priority 0 is the most important.
//!
//! ```
//! use core::ptr::NonNull;
//! use joblet::{Joblet, ThreadContext, Tree};
//!
//! #[repr(C)]
//! struct Job {
//!     joblet: Joblet, // first, so that a pointer to one is a pointer to the other
//!     value: u32,
//! }
//!
//! let tree: Tree<4> = Tree::new(1).expect("out of memory");
//! let mut context = ThreadContext::new(&tree);
//!
//! let job = Box::into_raw(Box::new(Job { joblet: Joblet::new(), value: 42 }));
//!
//! // SAFETY: the job stays where it is until it comes back, it is in no other tree, and 2 < 4.
//! unsafe { tree.add(&mut context, NonNull::new_unchecked(job.cast::<Joblet>()), 2) };
//!
//! while let Some(joblet) = tree.try_remove(&mut context) {
//!     // SAFETY: only boxed jobs were added, and a joblet comes back once.
//!     let job = unsafe { Box::from_raw(joblet.as_ptr().cast::<Job>()) };
//!     assert_eq!(job.value, 42);
//! }
//! ```
//!
//! The crate is `no_std`. The default feature `alloc` adds [`Tree::new`]; without it, build a tree in memory that
//! you own with [`Tree::new_in`].

#![no_std]
#![expect(
    unsafe_code,
    reason = "intrusive joblets, and entries that the masks hand from one thread to another, as in the C++ library"
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it a removal needs a stack frame and calls its cold paths"
)]

#[cfg(not(target_pointer_width = "64"))]
compile_error!("joblet needs a 64-bit target");

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(any(test, loom))]
extern crate std;

#[macro_use]
mod macros;

mod bits;
mod boost_context;
mod joblet;
mod node;
mod priority;
#[cfg(doctest)]
mod rejected;
mod settings;
mod stats;
mod sync;
mod thread_context;
mod tree;

/// Runs the example of the README.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct Readme;

pub use crate::boost_context::BoostContext;
pub use crate::joblet::{Handle, Joblet, JobletPtr, MAX_TAG, NUM_TAG_BITS};
pub use crate::priority::Priority;
pub use crate::settings::{
    ContextValidation, DefaultSettings, IdleMask, IdleWake, IdleWakeMode, InstructionSet,
    MultiDomain, NoIdleWake, SingleDomain, SingleSubtree, Topology, TopologyKind, TreeSettings,
};
#[cfg(feature = "cascade_stats")]
pub use crate::stats::CascadeStats;
pub use crate::stats::TreeStats;
pub use crate::thread_context::ThreadContext;
pub use crate::tree::{Tree, TreeInPlace};

/// The maximum number of priorities of any tree: the work masks of a leaf and its free mask share 128 bytes.
///
/// Each of them takes 8 bytes: one work mask per priority plus the free mask, so 15 priorities fill the line.
pub const MAX_PRIORITIES: usize = 15;

/// Nodes, trees and contexts are aligned to this size, and padded to it, so that no two of them share a line.
///
/// 128 bytes on x86-64, where the prefetcher of many processors (such as Zen+) pulls lines of 64 bytes in pairs, even
/// when the program is compiled for a generic one, and 256 bytes on `AArch64`, like
/// `std::hardware_destructive_interference_size` with GCC and Clang.
pub const FALSE_SHARING_SIZE: usize = if cfg!(target_arch = "aarch64") {
    256
} else {
    128
};

/// True when the assert checks are compiled in: in debug builds, or with the feature `assert_checks`.
pub const HAS_ASSERT_CHECKS: bool = cfg!(any(debug_assertions, feature = "assert_checks"));
