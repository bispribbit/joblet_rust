// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Free masks, allocation of entries, and the entry caches of the contexts.
//!
//! The free masks follow the rule of the work masks: a clear re-checks and restores. A leaf bit is only cleared when a
//! scan finds the leaf full, and a subtree bit only when a borrow finds the subtree full, because a population that
//! sits on a boundary would otherwise write the parents on every add and removal.
//!
//! See `free_mask_invariant.md`, `free_entry_cache.md` and `reservation_memory_order.md` in `docs/details` of the C++
//! library.

use super::{INVALID_INDEX, Tree, fetch_set_owned_bits};
use crate::bits::{lane_and_above_mask, scan_bit_from, scan_bits_from};
use crate::node::{Leaf, Subtree};
use crate::settings::TreeSettings;
use crate::sync::{AcqRel, Acquire, Relaxed, Release, likely, unlikely};
use crate::thread_context::{NO_CACHED_LEAF, ThreadContext};

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    /// Clears the free bit of a full leaf in its subtree, and checks the leaf again.
    ///
    /// It never goes on to the bits above: only the scan of a borrow clears those.
    #[inline]
    pub(super) fn clear_free_leaf_mask(&self, subtree_index: u32, leaf: &Leaf<N>, leaf_bit: u64) {
        let subtree = self.subtree(subtree_index);

        if subtree.free_leaves().load(Acquire) & leaf_bit == 0 {
            return; // Another thread cleared it.
        }

        // `AcqRel` orders this in the modification order of the mask with the release of `publish_free_leaf`: the check
        // below then sees the write to the free mask of the leaf that came before such a publish.
        subtree.free_leaves().fetch_and(!leaf_bit, AcqRel);

        // Restore the bit if an entry was freed during the clear.
        if unlikely(leaf.free_joblets.load(Acquire) != 0) {
            // The clear may have emptied the mask, so the restore cascades like any publish.
            self.publish_free_leaf(subtree, subtree_index, leaf_bit);
        }
    }

    /// Sets the free bit of a leaf in its subtree, and the bits above when the subtree had none.
    ///
    /// No load guards these writes. The test of the old mask is sound because our own read-modify-write returned it.
    #[inline]
    pub(super) fn publish_free_leaf(
        &self,
        subtree: &Subtree<N>,
        subtree_index: u32,
        leaf_bit: u64,
    ) {
        let old_free_leaves = subtree.free_leaves().fetch_or(leaf_bit, Release);

        if !Self::IS_SINGLE_SUBTREE && unlikely(old_free_leaves == 0) {
            if Self::IS_MULTI_DOMAIN {
                self.publish_domain_free_bit(subtree_index);
            } else {
                self.root().free().fetch_or(1 << subtree_index, Release);
            }
        }
    }

    /// Sets the free bit of a subtree in its domain, and the one of the domain in the root when the domain had none.
    #[inline]
    fn publish_domain_free_bit(&self, subtree_index: u32) {
        let domain_index = self.domain_of(subtree_index);

        if unlikely(
            self.domain(domain_index)
                .free()
                .fetch_or(1 << self.local_of(subtree_index), Release)
                == 0,
        ) {
            self.root().free().fetch_or(1 << domain_index, Release);
        }
    }

    /// Clears the free bit of a domain in the root, and restores it if a subtree of the domain has a free entry again.
    #[inline]
    fn clear_free_top_mask(&self, domain_index: u32) {
        let domain_bit = 1 << domain_index;

        self.root().free().fetch_and(!domain_bit, AcqRel);

        if unlikely(self.domain(domain_index).free().load(Acquire) != 0) {
            self.root().free().fetch_or(domain_bit, Release);
        }
    }

    /// Clears the free bit of a full subtree in the root, or in its domain, and restores it if a leaf has a free entry
    /// again.
    #[inline]
    fn clear_free_subtree_mask(&self, subtree_index: u32) {
        let subtree = self.subtree(subtree_index);

        if Self::IS_MULTI_DOMAIN {
            let domain_index = self.domain_of(subtree_index);
            let local_bit = 1 << self.local_of(subtree_index);

            let old_free_subtrees = self
                .domain(domain_index)
                .free()
                .fetch_and(!local_bit, AcqRel);

            // A leaf became free in the meantime: restore our bit, and the one of the domain if ours was the only one.
            if unlikely(subtree.free_leaves().load(Acquire) != 0) {
                self.publish_domain_free_bit(subtree_index);
                return;
            }

            // This was the last subtree of the domain with free entries.
            if old_free_subtrees & !local_bit == 0 {
                self.clear_free_top_mask(domain_index);
            }
        } else {
            let subtree_bit = 1 << subtree_index;

            self.root().free().fetch_and(!subtree_bit, AcqRel);

            if unlikely(subtree.free_leaves().load(Acquire) != 0) {
                self.root().free().fetch_or(subtree_bit, Release);
            }
        }
    }

    /// Returns true if another subtree may have a free entry. A hint: the borrow reads the masks again.
    #[inline(always)]
    pub(super) fn has_free_subtree_other_than(&self, subtree_index: u32) -> bool {
        if Self::IS_SINGLE_SUBTREE {
            return false;
        }

        if Self::IS_MULTI_DOMAIN {
            let domain_index = self.domain_of(subtree_index);

            return self.root().free().load(Relaxed) & !(1 << domain_index) != 0
                || self.domain(domain_index).free().load(Relaxed)
                    & !(1 << self.local_of(subtree_index))
                    != 0;
        }

        self.root().free().load(Relaxed) & !(1 << subtree_index) != 0
    }

    /// Takes one free entry of a leaf and returns its index in the leaf, or `None` when the leaf is full.
    ///
    /// It leaves the free bit of the leaf set when it takes the last entry: a population near the boundary of a leaf
    /// would otherwise clear and restore the line of the subtree on every pair of add and removal. Callers clear the
    /// bit when a scan finds the leaf full.
    #[inline(always)]
    fn try_reserve_free_entry(leaf: &Leaf<N>, joblet_lane_mask: u64) -> Option<u32> {
        let mut free_joblets = leaf.free_joblets.load(Acquire);

        while likely(free_joblets != 0) {
            let joblet_bit = scan_bit_from(free_joblets, joblet_lane_mask);
            // Clear one free bit. Acquire is enough: it pairs with the release of the previous owner of the entry, and
            // no reader needs a release from a reservation.
            let old_free_joblets = leaf.free_joblets.fetch_and(!joblet_bit, Acquire);

            if likely(old_free_joblets & joblet_bit != 0) {
                return Some(joblet_bit.trailing_zeros());
            }

            // Another thread won this entry: try again with the mask that the operation returned.
            free_joblets = old_free_joblets;
        }

        None
    }

    /// Takes up to `num_wanted` free entries of a leaf in as few read-modify-writes as possible, and returns them as a
    /// mask.
    ///
    /// Under contention it keeps the entries that it won, and tries again for the others. It leaves the free bit of the
    /// leaf set when it takes the last entry: callers clear it, see [`Self::try_reserve_free_entry`].
    #[inline]
    pub(super) fn try_reserve_free_entries(
        leaf: &Leaf<N>,
        joblet_lane_mask: u64,
        mut num_wanted: u32,
    ) -> u64 {
        let mut free_joblets = leaf.free_joblets.load(Acquire);
        let mut reserved_mask = 0;

        while free_joblets != 0 && num_wanted != 0 {
            let wanted_mask = scan_bits_from(free_joblets, joblet_lane_mask, num_wanted);
            // Reserve the run, with acquire like a single entry.
            let old_free_joblets = leaf.free_joblets.fetch_and(!wanted_mask, Acquire);
            let won_mask = old_free_joblets & wanted_mask;

            reserved_mask |= won_mask;
            num_wanted -= won_mask.count_ones();
            // Leave out the entries that we won, and the ones that we lost.
            free_joblets = old_free_joblets & !wanted_mask;
        }

        reserved_mask
    }

    /// Takes one free entry of a subtree, from any leaf outside `tried_leaves`. Clears the stale bits of the full
    /// leaves on the way.
    #[inline(always)]
    fn try_allocate_entry_by_scan(
        &self,
        subtree_index: u32,
        leaf_lane: u32,
        joblet_lane_mask: u64,
        mut tried_leaves: u64,
    ) -> Option<u32> {
        let subtree = self.subtree(subtree_index);
        let leaf_lane_mask = lane_and_above_mask(leaf_lane);

        let mut free_leaves = subtree.free_leaves().load(Acquire) & !tried_leaves;

        while free_leaves != 0 {
            let leaf_bit = scan_bit_from(free_leaves, leaf_lane_mask);
            let leaf_index =
                subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE + leaf_bit.trailing_zeros();
            let leaf = self.leaf(leaf_index);

            if let Some(joblet_index) = Self::try_reserve_free_entry(leaf, joblet_lane_mask) {
                return Some(leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE + joblet_index);
            }

            // The leaf is full: clear its bit, so that later scans skip it.
            self.clear_free_leaf_mask(subtree_index, leaf, leaf_bit);

            tried_leaves |= leaf_bit;
            free_leaves = subtree.free_leaves().load(Acquire) & !tried_leaves;
        }

        None
    }

    /// Takes up to `num_wanted` free entries of one leaf of a subtree, outside `tried_leaves`, which it adds to, so
    /// that a batch does not look at a full leaf twice.
    ///
    /// Returns the leaf and the entries, 0 when the subtree is full. Clears the stale bits of the full leaves on the
    /// way.
    #[inline]
    pub(super) fn try_reserve_free_entries_by_scan(
        &self,
        subtree_index: u32,
        leaf_lane: u32,
        joblet_lane_mask: u64,
        num_wanted: u32,
        tried_leaves: &mut u64,
    ) -> (u32, u64) {
        let subtree = self.subtree(subtree_index);
        let leaf_lane_mask = lane_and_above_mask(leaf_lane);

        let mut free_leaves = subtree.free_leaves().load(Acquire) & !*tried_leaves;

        while free_leaves != 0 {
            let leaf_bit = scan_bit_from(free_leaves, leaf_lane_mask);
            let leaf_index =
                subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE + leaf_bit.trailing_zeros();
            let leaf = self.leaf(leaf_index);

            let reserved_mask = Self::try_reserve_free_entries(leaf, joblet_lane_mask, num_wanted);
            if reserved_mask != 0 {
                return (leaf_index, reserved_mask);
            }

            // The leaf is full: clear its bit, so that later scans skip it.
            self.clear_free_leaf_mask(subtree_index, leaf, leaf_bit);

            *tried_leaves |= leaf_bit;
            free_leaves = subtree.free_leaves().load(Acquire) & !*tried_leaves;
        }

        (0, 0)
    }

    /// Takes one free entry of a subtree, from the leaf of the hint if it can.
    ///
    /// It probes that leaf directly, which saves a load of the mask of the subtree on the common path.
    #[inline(always)]
    pub(super) fn try_allocate_entry(
        &self,
        subtree_index: u32,
        allocation_hint: u32,
    ) -> Option<u32> {
        let leaf_lane = Self::BIAS.leaf_lane(allocation_hint);
        let joblet_lane_mask = lane_and_above_mask(Self::BIAS.joblet_lane(allocation_hint));

        let leaf_index = subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE + leaf_lane;
        let leaf = self.leaf(leaf_index);

        if let Some(joblet_index) = Self::try_reserve_free_entry(leaf, joblet_lane_mask) {
            return Some(leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE + joblet_index);
        }

        // The leaf of the hint is full: clear its bit, and scan the others.
        let leaf_bit = 1 << leaf_lane;

        self.clear_free_leaf_mask(subtree_index, leaf, leaf_bit);
        self.try_allocate_entry_by_scan(subtree_index, leaf_lane, joblet_lane_mask, leaf_bit)
    }

    /// Takes a free entry of another subtree, or returns [`INVALID_INDEX`] when the whole tree is full.
    #[inline(always)]
    pub(super) fn try_borrow_free_entry(&self, subtree_index: u32, allocation_hint: u32) -> u32 {
        let leaf_lane = Self::BIAS.leaf_lane(allocation_hint);
        let joblet_lane_mask = lane_and_above_mask(Self::BIAS.joblet_lane(allocation_hint));

        if Self::IS_MULTI_DOMAIN {
            return self.try_borrow_free_entry_from_domains(
                subtree_index,
                leaf_lane,
                joblet_lane_mask,
            );
        }

        // Look for a lender from one past our own subtree, and wrap.
        let subtree_lane_mask = lane_and_above_mask(subtree_index);

        let mut tried_subtrees = 1 << subtree_index;
        let mut lenders = self.root().free().load(Relaxed) & !tried_subtrees;

        while lenders != 0 {
            let lender_bit = scan_bit_from(lenders, subtree_lane_mask);
            let lender_index = lender_bit.trailing_zeros();

            if let Some(entry_index) =
                self.try_allocate_entry_by_scan(lender_index, leaf_lane, joblet_lane_mask, 0)
            {
                return entry_index;
            }

            // The lender is full: clear its bit, so that later borrows skip it.
            self.clear_free_subtree_mask(lender_index);

            tried_subtrees |= lender_bit;
            lenders = self.root().free().load(Relaxed) & !tried_subtrees;
        }

        INVALID_INDEX
    }

    /// Looks for a lender in our own domain first, and then in the others.
    #[inline(always)]
    fn try_borrow_free_entry_from_domains(
        &self,
        subtree_index: u32,
        leaf_lane: u32,
        joblet_lane_mask: u64,
    ) -> u32 {
        let own_domain_index = self.domain_of(subtree_index);
        let domain_lane_mask = lane_and_above_mask(own_domain_index);

        let mut tried_domains = 0;
        let mut domain_index = own_domain_index;

        loop {
            let is_own_domain = domain_index == own_domain_index;
            let local_lane = if is_own_domain {
                self.local_of(subtree_index)
            } else {
                0
            };
            let local_lane_mask = lane_and_above_mask(local_lane);
            let first_subtree_index = self.first_subtree_of(domain_index);
            let domain = self.domain(domain_index);

            let mut tried_locals = if is_own_domain { 1u64 << local_lane } else { 0 };
            let mut lenders = domain.free().load(Relaxed) & !tried_locals;

            while lenders != 0 {
                let lender_bit = scan_bit_from(lenders, local_lane_mask);
                let lender_index = first_subtree_index + lender_bit.trailing_zeros();

                if let Some(entry_index) =
                    self.try_allocate_entry_by_scan(lender_index, leaf_lane, joblet_lane_mask, 0)
                {
                    return entry_index;
                }

                // The lender is full: clear its bit, and the one of the domain when it was the last lender there.
                self.clear_free_subtree_mask(lender_index);

                tried_locals |= lender_bit;
                lenders = domain.free().load(Relaxed) & !tried_locals;
            }

            let domain_bit = 1u64 << domain_index;

            // Clear the stale bit of another domain that has nothing free.
            if !is_own_domain
                && domain.free().load(Relaxed) == 0
                && self.root().free().load(Relaxed) & domain_bit != 0
            {
                self.clear_free_top_mask(domain_index);
            }

            tried_domains |= domain_bit;

            let lender_domains = self.root().free().load(Relaxed) & !tried_domains;
            if lender_domains == 0 {
                return INVALID_INDEX;
            }

            domain_index = scan_bit_from(lender_domains, domain_lane_mask).trailing_zeros();
        }
    }

    /// Moves the release cache into the empty add cache, if its leaf is in our own subtree, and takes one entry.
    ///
    /// This costs no atomics, and takes nothing from the tree that a spilled joblet could wait for.
    #[inline]
    pub(super) fn try_take_release_cache_entry(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        subtree_index: u32,
    ) -> Option<u32> {
        joblet_assert!(
            context.cached_entry_mask == 0,
            "the add cache must be empty before it is refilled"
        );

        let release_entry_mask = context.release_entry_mask;
        if release_entry_mask == 0 {
            return None;
        }

        let leaf_index = if S::FREE_ENTRY_CACHE_BY_POINTER {
            self.leaf_index_of(context.release_leaf)
        } else {
            context.release_leaf_index
        };

        // Only take over a leaf of our own subtree, so that adds stay local.
        if leaf_index / S::NUM_LEAF_NODES_PER_SUBTREE != subtree_index {
            return None;
        }

        let taken_bit = release_entry_mask.isolate_lowest_one();
        let first_entry_index = leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE;

        context.cached_leaf_index = leaf_index;
        context.cached_leaf = context.release_leaf;
        context.cached_leaf_entries = self.entry(first_entry_index);
        context.cached_entry_mask = release_entry_mask ^ taken_bit;

        Self::clear_release_cache(context);

        Some(first_entry_index + taken_bit.trailing_zeros())
    }

    /// Marks the release cache as empty.
    #[inline(always)]
    const fn clear_release_cache(context: &mut ThreadContext<'_, N, S>) {
        if !S::FREE_ENTRY_CACHE_BY_POINTER {
            context.release_leaf_index = NO_CACHED_LEAF;
        }

        context.release_leaf = core::ptr::null();
        context.release_entry_mask = 0;
    }

    /// Fills the empty add cache with a run of entries of our subtree, and takes one.
    ///
    /// The run is bounded rather than a whole leaf, so that not every refill has to clear the free bit of a leaf.
    #[inline]
    pub(super) fn try_refill_free_entry_cache(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        subtree_index: u32,
    ) -> Option<u32> {
        joblet_assert!(
            context.cached_entry_mask == 0,
            "the add cache must be empty before it is refilled"
        );

        // Probe the leaf of the hint directly, before any scan of the free leaves.
        let leaf_lane = Self::BIAS.leaf_lane(context.allocation_hint);
        let joblet_lane_mask = lane_and_above_mask(Self::BIAS.joblet_lane(context.allocation_hint));

        let mut leaf_index = subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE + leaf_lane;
        let mut reserved_mask = Self::try_reserve_free_entries(
            self.leaf(leaf_index),
            joblet_lane_mask,
            Self::NUM_CACHED_FREE_ENTRIES,
        );

        if unlikely(reserved_mask == 0) {
            // The leaf of the hint is full: clear its bit, and scan the others.
            let mut tried_leaves = 1 << leaf_lane;

            self.clear_free_leaf_mask(subtree_index, self.leaf(leaf_index), tried_leaves);

            (leaf_index, reserved_mask) = self.try_reserve_free_entries_by_scan(
                subtree_index,
                leaf_lane,
                joblet_lane_mask,
                Self::NUM_CACHED_FREE_ENTRIES,
                &mut tried_leaves,
            );

            if unlikely(reserved_mask == 0) {
                return None;
            }
        }

        // Take the lowest entry, and cache the rest.
        let taken_bit = reserved_mask.isolate_lowest_one();
        let first_entry_index = leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE;

        context.cached_leaf_index = leaf_index;
        context.cached_leaf = self.leaf(leaf_index);
        context.cached_leaf_entries = self.entry(first_entry_index);
        context.cached_entry_mask = reserved_mask ^ taken_bit;

        Some(first_entry_index + taken_bit.trailing_zeros())
    }

    /// Returns the index of a leaf from its address.
    #[inline(always)]
    fn leaf_index_of(&self, leaf: *const Leaf<N>) -> u32 {
        // Every leaf pointer comes from this tree, so this is `offset_from`, without its unsafe contract.
        ((leaf.addr() - self.nodes.leaves.addr()) / size_of::<Leaf<N>>()) as u32
    }

    /// Returns entries of one leaf that the caller owns to the tree, in one read-modify-write. The leaf may be null
    /// when the mask is empty.
    #[inline(always)]
    pub(super) fn release_entry_run(&self, leaf: *const Leaf<N>, entry_mask: u64) {
        // Look at the mask before the leaf: an empty cache holds a null pointer.
        if entry_mask == 0 {
            return;
        }

        // The leaf can be in any subtree, so its place comes from its address.
        let leaf_index = self.leaf_index_of(leaf);
        joblet_assert!(
            leaf_index < self.nodes.num_leaves,
            "the leaf belongs to another tree"
        );

        // SAFETY: a cache with entries has a leaf, and it is a leaf of this tree.
        let leaf = unsafe { &*leaf };

        // The release orders our accesses to the entries before the ones of the thread that claims them next. We own
        // the entries, so their free bits are clear and an addition can set them.
        if unlikely(fetch_set_owned_bits(&leaf.free_joblets, entry_mask) == 0) {
            // The leaf was full until now: publish it, and do not guard that with a load.
            let subtree_index = if Self::IS_SINGLE_SUBTREE {
                0
            } else {
                leaf_index / S::NUM_LEAF_NODES_PER_SUBTREE
            };
            let leaf_bit = 1 << (leaf_index % S::NUM_LEAF_NODES_PER_SUBTREE);

            self.publish_free_leaf(self.subtree(subtree_index), subtree_index, leaf_bit);
        }
    }

    /// Returns the entries of both caches of a context to the tree. [`ThreadContext::flush`] calls it, and so does the
    /// drop of a context.
    pub(crate) fn flush_free_entry_cache(&self, context: &mut ThreadContext<'_, N, S>) {
        // Empty the caches before the release, so that another flush has nothing to do.
        let cached_leaf = context.cached_leaf;
        let cached_entry_mask = core::mem::take(&mut context.cached_entry_mask);
        let release_leaf = context.release_leaf;
        let release_entry_mask = context.release_entry_mask;

        context.cached_leaf = core::ptr::null();
        context.cached_leaf_entries = core::ptr::null();
        Self::clear_release_cache(context);

        self.release_entry_run(cached_leaf, cached_entry_mask);
        self.release_entry_run(release_leaf, release_entry_mask);
    }
}
