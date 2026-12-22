// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Publishes and clears of the work masks.
//!
//! A publish goes up from the leaf and stops at the first mask that was not empty. A clear goes up from an empty leaf,
//! re-checks the child after every clear, and restores the bit, and every bit above it, when work appeared.
//!
//! The test for an empty mask in a publish is sound because it uses the value that our own read-modify-write returned.
//! See `work_mask_invariant.md` and `multi_domain_tree.md` in `docs/details` of the C++ library.

use super::{Tree, fetch_set_owned_bits};
use crate::joblet::Joblet;
use crate::node::{Leaf, Subtree};
use crate::settings::{IdleWakeMode, TreeSettings};
use crate::sync::{AcqRel, Acquire, Release, root_clear_pause, unlikely};

/// Increments a counter of the feature `cascade_stats`.
macro_rules! count_cascade {
    ($subtree:expr, $counter:ident) => {
        #[cfg(feature = "cascade_stats")]
        $subtree
            .cascades
            .$counter
            .fetch_add(1, crate::sync::Relaxed);
    };
}

/// What an add returns: nothing, or the idle mask when the settings ask for it.
pub(super) type AddResult<S> = <<S as TreeSettings>::IdleWake as IdleWakeMode>::AddResult;

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    /// Stores a joblet into an entry that the caller owns, and publishes it.
    #[inline]
    pub(super) fn publish_entry(&self, entry_index: u32, joblet: *mut Joblet, priority: u32) {
        // The store comes before the arithmetic so that it issues ahead of the locked publish. That was worth about 3%
        // on Zen+ in the C++ library.
        self.write_entry(entry_index, joblet);

        // The leaf comes from the entry, because a borrowed entry belongs to another subtree.
        let leaf_index = entry_index / S::NUM_JOBLETS_PER_LEAF_NODE;
        let joblet_bit = 1 << (entry_index % S::NUM_JOBLETS_PER_LEAF_NODE);

        self.publish_work_masks(self.leaf(leaf_index), leaf_index, joblet_bit, priority);
    }

    /// Stores a run of joblets into entries of one leaf that the caller owns, and publishes them at once.
    ///
    /// Takes as many joblets as `reserved_mask` has bits, from the start of `joblets`. Plain stores are enough, because
    /// the release of that one publish makes all the entries visible together.
    #[inline]
    pub(super) fn publish_entries(
        &self,
        leaf_index: u32,
        reserved_mask: u64,
        joblets: &[S::Handle],
        priority: u32,
    ) {
        use crate::joblet::Handle;

        joblet_assert!(reserved_mask != 0, "reserved_mask must not be zero");

        let first_entry_index = leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE;
        let leaf_entries = self.entry(first_entry_index);

        let mut remaining_mask = reserved_mask;
        let mut joblet = joblets.as_ptr();

        joblet_assert!(
            reserved_mask.count_ones() as usize <= joblets.len(),
            "more entries than joblets"
        );

        while remaining_mask != 0 {
            // SAFETY: the caller reserved at most `joblets.len()` entries, and it owns these ones.
            unsafe {
                (*leaf_entries.add(remaining_mask.trailing_zeros() as usize))
                    .set((*joblet).into_raw());
                joblet = joblet.add(1);
            }

            remaining_mask &= remaining_mask - 1;
        }

        let old_leaf_mask =
            fetch_set_owned_bits(self.leaf(leaf_index).pending_work(priority), reserved_mask);

        // In place rather than through the out-of-line helper, so that a batch pays no call.
        if unlikely(old_leaf_mask == 0) {
            self.publish_work_masks_above_leaf_in_place(leaf_index, priority);
        }
    }

    /// Sets work bits of a leaf that the caller owns, and the bits above when the leaf had none.
    #[inline]
    pub(super) fn publish_work_masks(
        &self,
        leaf: &Leaf<N>,
        leaf_index: u32,
        joblet_bits: u64,
        priority: u32,
    ) {
        joblet_assert!(joblet_bits != 0, "joblet_bits must not be zero");

        if unlikely(fetch_set_owned_bits(leaf.pending_work(priority), joblet_bits) == 0) {
            self.publish_work_masks_above_leaf(leaf_index, priority);
        }
    }

    /// Like [`Self::publish_entry`] for an add, which returns the idle mask when the settings ask for it.
    #[inline(always)]
    pub(super) fn publish_entry_for_add(
        &self,
        entry_index: u32,
        joblet: *mut Joblet,
        priority: u32,
    ) -> AddResult<S> {
        // The store comes first, see `publish_entry`.
        self.write_entry(entry_index, joblet);

        let leaf_index = entry_index / S::NUM_JOBLETS_PER_LEAF_NODE;
        let joblet_bit = 1 << (entry_index % S::NUM_JOBLETS_PER_LEAF_NODE);

        self.publish_work_masks_for_add(self.leaf(leaf_index), leaf_index, joblet_bit, priority)
    }

    /// Like [`Self::publish_work_masks`] for an add, which returns the idle mask when the settings ask for it.
    #[inline(always)]
    pub(super) fn publish_work_masks_for_add(
        &self,
        leaf: &Leaf<N>,
        leaf_index: u32,
        joblet_bits: u64,
        priority: u32,
    ) -> AddResult<S> {
        joblet_assert!(joblet_bits != 0, "joblet_bits must not be zero");

        if unlikely(fetch_set_owned_bits(leaf.pending_work(priority), joblet_bits) == 0) {
            return self.publish_work_masks_above_leaf_for_add(leaf_index, priority);
        }

        self.finish_add()
    }

    per_instruction_set! {
        /// Out of line so that the write of the leaf keeps fewer registers live and an add has no stack frame.
        fn publish_work_masks_above_leaf(leaf_index: u32, priority: u32) = publish_work_masks_above_leaf_body;
    }

    #[inline(always)]
    fn publish_work_masks_above_leaf_body(&self, leaf_index: u32, priority: u32) {
        self.publish_work_masks_above_leaf_in_place(leaf_index, priority);
    }

    per_instruction_set! {
        /// Like [`Self::publish_work_masks_above_leaf`] for an add, which returns the idle mask when the settings ask
        /// for it.
        fn publish_work_masks_above_leaf_for_add(leaf_index: u32, priority: u32) -> AddResult<S> = publish_work_masks_above_leaf_for_add_body;
    }

    #[inline(always)]
    fn publish_work_masks_above_leaf_for_add_body(
        &self,
        leaf_index: u32,
        priority: u32,
    ) -> AddResult<S> {
        self.publish_work_masks_above_leaf_in_place(leaf_index, priority);
        self.finish_add()
    }

    /// Sets the bit of a leaf in its subtree, and the one of the subtree in the root, or in its domain, when the
    /// subtree had none.
    ///
    /// Always inlined, for the callers that go on after the publish, like a batch: it costs them no call.
    #[inline(always)]
    pub(super) fn publish_work_masks_above_leaf_in_place(&self, leaf_index: u32, priority: u32) {
        // A borrowed entry belongs to another subtree, so the subtree comes from the leaf and not from the context.
        let subtree_index = if Self::IS_SINGLE_SUBTREE {
            0
        } else {
            leaf_index / S::NUM_LEAF_NODES_PER_SUBTREE
        };
        let leaf_bit = 1 << (leaf_index % S::NUM_LEAF_NODES_PER_SUBTREE);

        let subtree = self.subtree(subtree_index);

        count_cascade!(subtree, num_publish_to_subtree);

        if Self::IS_SINGLE_SUBTREE {
            subtree.pending_work(priority).fetch_or(leaf_bit, Release);
            return;
        }

        if unlikely(subtree.pending_work(priority).fetch_or(leaf_bit, Release) == 0) {
            count_cascade!(subtree, num_publish_to_root);

            if Self::IS_MULTI_DOMAIN {
                self.publish_domain_work_bit(priority, subtree_index);
            } else {
                self.root()
                    .pending_work(priority)
                    .fetch_or(1 << subtree_index, Release);
            }
        }
    }

    /// Sets the bit of a subtree in its domain, and the one of the domain in the root when the domain had none.
    #[inline(always)]
    fn publish_domain_work_bit(&self, priority: u32, subtree_index: u32) {
        let domain_index = self.domain_of(subtree_index);
        let local_bit = 1 << self.local_of(subtree_index);

        if unlikely(
            self.domain(domain_index)
                .pending_work(priority)
                .fetch_or(local_bit, Release)
                == 0,
        ) {
            self.root()
                .pending_work(priority)
                .fetch_or(1 << domain_index, Release);
        }
    }

    /// Restores the bits of a subtree in its domain and of the domain in the root, whatever they are: another thread
    /// may have cleared the root bit while the domain was empty.
    #[inline(always)]
    fn restore_domain_work_bit(&self, priority: u32, subtree_index: u32) {
        let domain_index = self.domain_of(subtree_index);

        self.domain(domain_index)
            .pending_work(priority)
            .fetch_or(1 << self.local_of(subtree_index), Release);
        self.root()
            .pending_work(priority)
            .fetch_or(1 << domain_index, Release);
    }

    /// Clears the bit of a leaf in its subtree, checks the leaf again, and clears the bits above when it was the last
    /// one.
    #[inline]
    pub(super) fn clear_work_masks(
        &self,
        priority: u32,
        subtree_index: u32,
        leaf: &Leaf<N>,
        leaf_bit: u64,
    ) {
        let subtree = self.subtree(subtree_index);

        if subtree.pending_work(priority).load(Acquire) & leaf_bit == 0 {
            return; // Another thread cleared it.
        }

        count_cascade!(subtree, num_clear_to_subtree);

        // This has to be a read-modify-write, so that the clear and the adds of other threads share one modification
        // order.
        let new_subtree_mask =
            subtree.pending_work(priority).fetch_and(!leaf_bit, AcqRel) & !leaf_bit;

        // Check the leaf again, after the clear.
        if unlikely(leaf.pending_work(priority).load(Acquire) != 0) {
            subtree.pending_work(priority).fetch_or(leaf_bit, Release);

            // The clear may have emptied the subtree for long enough that another thread cleared the bits above.
            // Restore them too, and do not guard that with a load.
            if Self::IS_MULTI_DOMAIN {
                self.restore_domain_work_bit(priority, subtree_index);
            } else if !Self::IS_SINGLE_SUBTREE {
                self.root()
                    .pending_work(priority)
                    .fetch_or(1 << subtree_index, Release);
            }

            return;
        }

        // This was the last leaf of the subtree with work: clear the bit above too.
        if !Self::IS_SINGLE_SUBTREE && unlikely(new_subtree_mask == 0) {
            self.clear_root_work_mask(priority, subtree_index, subtree);
        }
    }

    /// Clears the bit of a subtree in the root, or in its domain, if it is set. The load saves the read-modify-write
    /// when the bit is clear already.
    ///
    /// Always inlined, to keep stack frames out of the hot removals.
    #[inline(always)]
    pub(super) fn clear_root_work_mask(
        &self,
        priority: u32,
        subtree_index: u32,
        subtree: &Subtree<N>,
    ) {
        let (parent, subtree_bit) = if Self::IS_MULTI_DOMAIN {
            (
                self.domain(self.domain_of(subtree_index)),
                1u64 << self.local_of(subtree_index),
            )
        } else {
            (self.root(), 1u64 << subtree_index)
        };

        if parent.pending_work(priority).load(Acquire) & subtree_bit != 0 {
            self.clear_set_root_work_mask(priority, subtree_index, subtree);
        }
    }

    /// Clears the bit of a subtree in the root, or in its domain, for a caller that saw it set.
    ///
    /// That saves another load of the shared line of the root, which the caller has just read.
    #[inline(always)]
    pub(super) fn clear_set_root_work_mask(
        &self,
        priority: u32,
        subtree_index: u32,
        subtree: &Subtree<N>,
    ) {
        if Self::IS_MULTI_DOMAIN {
            self.clear_domain_work_bit(priority, subtree_index, subtree);
            return;
        }

        let subtree_bit = 1 << subtree_index;

        count_cascade!(subtree, num_clear_to_root);

        // Pause only when another subtree holds work, so that a single thread pays no barrier.
        let old_root_mask = self
            .root()
            .pending_work(priority)
            .fetch_and(!subtree_bit, AcqRel);
        if old_root_mask & !subtree_bit != 0 {
            root_clear_pause();
        }

        // Check the subtree again after the clear, and restore our bit if work appeared.
        if unlikely(subtree.pending_work(priority).load(Acquire) != 0) {
            self.root()
                .pending_work(priority)
                .fetch_or(subtree_bit, Release);
            root_clear_pause();
        }
    }

    /// Clears the bit of a subtree in its domain, checks the subtree again, and clears the bit of the domain when it
    /// was the last one.
    #[inline]
    pub(super) fn clear_domain_work_bit(
        &self,
        priority: u32,
        subtree_index: u32,
        subtree: &Subtree<N>,
    ) {
        let domain_index = self.domain_of(subtree_index);
        let local_bit = 1 << self.local_of(subtree_index);

        count_cascade!(subtree, num_clear_to_root);

        let old_domain_mask = self
            .domain(domain_index)
            .pending_work(priority)
            .fetch_and(!local_bit, AcqRel);

        // Check the subtree again, and restore both levels: another thread may have cleared the bit of the domain.
        if unlikely(subtree.pending_work(priority).load(Acquire) != 0) {
            self.restore_domain_work_bit(priority, subtree_index);
            return;
        }

        // This was the last subtree of the domain with work.
        if old_domain_mask & !local_bit == 0 {
            self.clear_top_work_mask(priority, domain_index);
        }
    }

    /// Clears the bit of a domain in the root, and restores it if a subtree of the domain has work again.
    #[inline]
    pub(super) fn clear_top_work_mask(&self, priority: u32, domain_index: u32) {
        let domain_bit = 1 << domain_index;

        self.root()
            .pending_work(priority)
            .fetch_and(!domain_bit, AcqRel);

        if unlikely(
            self.domain(domain_index)
                .pending_work(priority)
                .load(Acquire)
                != 0,
        ) {
            self.root()
                .pending_work(priority)
                .fetch_or(domain_bit, Release);
        }
    }
}
