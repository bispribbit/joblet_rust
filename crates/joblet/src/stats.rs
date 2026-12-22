// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

/// A snapshot of the work and the free entries of a [`Tree`](crate::Tree), for tests and diagnostics.
///
/// Every entry is either free or holds one resident joblet, so once every context is flushed:
/// `num_free_entries + num_total_joblets - num_spilled_joblets` is the capacity of the tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(clippy::struct_field_names, reason = "the names of the C++ library")]
pub struct TreeStats<const N: usize> {
    /// The number of subtrees.
    pub num_subtrees: u32,
    /// The joblets in the tree at every priority, resident and spilled.
    pub num_total_joblets: u32,
    /// The joblets in the tree at each priority, resident and spilled.
    pub num_joblets: [u32; N],
    /// The part of `num_total_joblets` that waits on spill lists because no entry was free.
    pub num_spilled_joblets: u32,
    /// The entries in the free masks of the tree. Entries cached by a context do not count until it is flushed.
    pub num_free_entries: u32,
    /// The adds into a full tree that evicted a less important joblet, since the tree was built.
    #[cfg(feature = "eviction_stats")]
    pub num_evictions: u64,
}

impl<const N: usize> Default for TreeStats<N> {
    fn default() -> Self {
        Self {
            num_subtrees: 0,
            num_total_joblets: 0,
            num_joblets: [0; N],
            num_spilled_joblets: 0,
            num_free_entries: 0,
            #[cfg(feature = "eviction_stats")]
            num_evictions: 0,
        }
    }
}

/// Counts of the work mask writes above the leaves, which tell how often a workload contends on shared lines.
#[cfg(feature = "cascade_stats")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(clippy::struct_field_names, reason = "the names of the C++ library")]
pub struct CascadeStats {
    /// Publishes into an empty leaf, which write the subtree mask.
    pub num_publish_to_subtree: u64,
    /// The part of `num_publish_to_subtree` that found the subtree empty and wrote the root mask.
    pub num_publish_to_root: u64,
    /// Clears of an empty leaf whose subtree bit was still set.
    pub num_clear_to_subtree: u64,
    /// The part of `num_clear_to_subtree` that emptied the subtree mask and wrote the root mask.
    pub num_clear_to_root: u64,
}
