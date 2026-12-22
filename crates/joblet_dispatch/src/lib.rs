// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! A [`joblet`] work tree of 4 priorities that picks its instructions at run time.
//!
//! A program compiled for the baseline of its architecture runs everywhere, and misses the bit manipulation of
//! x86-64-v3 or the atomics of newer ARM processors. This crate compiles the hot functions of the tree for both, and
//! calls the ones that the processor has:
//!
//! | Architecture | [`Build::Portable`] | [`Build::Fast`] |
//! | --- | --- | --- |
//! | x86-64 | what the program is compiled for | x86-64-v3: AVX2, BMI1, BMI2, LZCNT and POPCNT |
//! | `AArch64` | what the program is compiled for | LSE atomics and `RCpc` loads |
//!
//! The features are read once, on the first use, and select the fastest build that the processor supports. Each build
//! has two topologies: one domain of up to 64 subtrees, and up to 64 domains of up to 64 subtrees each. The [`Layout`]
//! of a tree selects one of them.
//!
//! Every call goes through a pointer. When you know the processor, compile the program for it and use [`joblet::Tree`]
//! instead, which inlines the adds.
//!
//! ```
//! use core::ptr::NonNull;
//! use joblet::{Joblet, Priority};
//! use joblet_dispatch::{Layout, ThreadContext, Tree};
//!
//! let joblet = Joblet::new();
//! let tree = Tree::new(Layout::SingleDomain(1)).expect("no memory");
//! let mut context = ThreadContext::new(&tree);
//!
//! // SAFETY: the joblet outlives its stay in the tree.
//! unsafe { tree.add(&mut context, NonNull::from(&joblet), Priority::Normal as u32) };
//! assert_eq!(tree.try_remove(&mut context), Some(NonNull::from(&joblet)));
//! ```

#![expect(
    unsafe_code,
    reason = "the tables of functions erase the type of the tree"
)]

mod context;
mod cpu;
mod table;
mod tree;

pub use crate::context::{BoostContext, ThreadContext};
pub use crate::cpu::{Build, CpuFeatures};
pub use crate::tree::{Layout, Tree};

/// The number of priorities of the tree.
pub const NUM_PRIORITIES: usize = 4;

/// The mask with every priority of the tree.
pub const ALL_PRIORITIES_MASK: u32 = (1 << NUM_PRIORITIES) - 1;

/// The steal mask that allows every subtree, or every domain of a tree of several.
pub const ALL_SUBTREES_MASK: u64 = u64::MAX;

/// The counts of [`Tree::stats`].
pub type TreeStats = joblet::TreeStats<NUM_PRIORITIES>;
