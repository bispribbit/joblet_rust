// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Drains of one subtree at one priority, and bulk steals.
//!
//! See `descent_and_tail_calls.md`, `descent_bias.md` and `bulk_steal.md` in `docs/details` of the C++ library.

use core::ptr;

use super::removal::DrainTarget;
use super::{Tree, fetch_set_owned_bits};
use crate::bits::{has_at_least_bits, lane_and_above_mask, scan_bit_from, scan_bits_from};
use crate::joblet::Joblet;
use crate::node::{Leaf, Subtree};
use crate::settings::TreeSettings;
use crate::sync::{Acquire, Relaxed, likely, unlikely};
use crate::thread_context::ThreadContext;

/// The removals in a row from one leaf after which the bias steps to the next leaf.
///
/// The leaf lane normally steps when the joblet lane carries. A thread that keeps finding the last entry taken wraps
/// inside the leaf and never carries, so this bounds its stay. Do not step on every wrap instead: that moves a thread
/// out of a contended leaf and multiplies its retries. Do not count across all the leaves either: such a count can run
/// out in the same full leaf on every lap, and starve its upper entries.
///
/// The count starts again when the bias reaches joblet lane 0, after a carry or a step. 128 and 1024 measured the same
/// in the C++ library, and 128 is the fairer one.
const MAX_LEAF_RESIDENCY: u32 = 128;

/// A leaf with fewer joblets than that is not worth a bulk steal.
const BULK_STEAL_MIN_JOBLETS: u32 = 8;
/// The most joblets of one bulk steal, a cap that keeps it fair.
const BULK_STEAL_MAX_JOBLETS: u32 = 32;

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    /// Where the entry index starts in the argument of `finish_removal_slow`: above the priority, and the flag that
    /// asks for a clear of the work masks.
    const ENTRY_SHIFT: u32 = Self::PRIORITY_BITS + 1;

    /// Counts a removal from the current leaf, and returns the bits that make the bias step out of it when it is time.
    #[inline(always)]
    const fn count_leaf_residency(context: &mut ThreadContext<'_, N, S>) -> u32 {
        let is_first = Self::BIAS.joblet_lane(context.descent_bias) == 0;
        let leaf_residency = (if is_first {
            0
        } else {
            context.descent_residency
        }) + 1;

        context.descent_residency = leaf_residency;
        Self::leaf_step_mask(leaf_residency)
    }

    /// Returns the bits that fill the joblet lane when it is time to leave the leaf, or 0. The bias then advances
    /// without a branch.
    #[inline(always)]
    const fn leaf_step_mask(leaf_residency: u32) -> u32 {
        if leaf_residency & (MAX_LEAF_RESIDENCY - 1) == 0 {
            S::NUM_JOBLETS_PER_LEAF_NODE - 1
        } else {
            0
        }
    }

    /// Moves the bias past an entry that was removed, and points the next allocation at it: the next removal moves on,
    /// and the next add reuses the entry.
    ///
    /// A `leaf_step_mask` other than 0 fills the joblet lane, so that the addition carries to lane 0 of the next leaf.
    #[inline(always)]
    const fn advance_bias(
        context: &mut ThreadContext<'_, N, S>,
        entry_index: u32,
        leaf_step_mask: u32,
    ) {
        context.descent_bias = (entry_index | leaf_step_mask) + 1;
        context.allocation_hint = entry_index;
    }

    /// Reserves one joblet of a leaf. Returns its bit, and whether the leaf is empty now.
    #[inline(always)]
    fn try_reserve_joblet_in_leaf(
        context: &mut ThreadContext<'_, N, S>,
        leaf: &Leaf<N>,
        priority: u32,
        joblet_lane_mask: u64,
    ) -> Option<(u64, bool)> {
        let mut leaf_mask = leaf.pending_work(priority).load(Acquire);

        while likely(leaf_mask != 0) {
            let joblet_bit = scan_bit_from(leaf_mask, joblet_lane_mask);
            // Clear one bit. Acquire is enough: it pairs with the release of the add that published the joblet.
            let old_leaf_mask = leaf.pending_work(priority).fetch_and(!joblet_bit, Acquire);

            if likely(old_leaf_mask & joblet_bit != 0) {
                return Some((joblet_bit, old_leaf_mask == joblet_bit));
            }

            // Another thread won this one: there is contention, so arm the bulk steals. Then try again with the mask
            // that the operation returned.
            context.bulk_steal_armed = 1;
            leaf_mask = old_leaf_mask;
        }

        None
    }

    /// Tries the first leaf from the lane on, and jumps to the retry for the others: `drain_local_retry` when
    /// `is_local_drain` is set, which is a constant in both callers.
    ///
    /// This is the fast path of the split drain, and needs no stack frame.
    #[inline(always)]
    fn try_remove_from_first_leaf(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        target: DrainTarget<'_, N>,
        subtree_mask: u64,
        is_local_drain: bool,
    ) -> *mut Joblet {
        // The address of the subtree waits until it is needed: on Win64 it is not part of the target.
        let priority = Self::target_priority(target);
        let subtree_index = Self::target_subtree_index(target);

        // Compute the lane masks here, so that a removal that finds no work never pays for them.
        let leaf_lane_mask = lane_and_above_mask(Self::BIAS.leaf_lane(context.descent_bias));
        let joblet_lane_mask = lane_and_above_mask(Self::BIAS.joblet_lane(context.descent_bias));

        // Counted here, next to the loads of the masks. The retry reads the count and does not add to it.
        let leaf_step_mask = Self::count_leaf_residency(context);

        let leaf_bit = scan_bit_from(subtree_mask, leaf_lane_mask);
        let leaf_index = leaf_bit.trailing_zeros() + subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE;
        let leaf = self.leaf(leaf_index);

        let Some((joblet_bit, is_leaf_empty)) =
            Self::try_reserve_joblet_in_leaf(context, leaf, priority, joblet_lane_mask)
        else {
            core::hint::cold_path();

            // The first leaf was empty: clear its bit and scan the others. These have to stay jumps.
            return if is_local_drain {
                self.drain_local_retry(context, target, subtree_mask)
            } else {
                self.try_remove_from_subtree_at_priority_retry(context, target, subtree_mask)
            };
        };

        let entry_index = leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE + joblet_bit.trailing_zeros();

        self.finish_removal(
            context,
            self.target_subtree(target),
            priority,
            leaf,
            entry_index,
            is_leaf_empty,
            leaf_step_mask,
        )
    }

    per_instruction_set! {
        /// The drain of a root scan. Out of line, so that the frame of the root scan keeps its shape.
        pub(super) fn try_remove_from_subtree_at_priority(context: &mut ThreadContext<'_, N, S>, target: DrainTarget<'_, N>, subtree_mask: u64) -> *mut Joblet = try_remove_from_subtree_at_priority_body;
    }

    #[inline(always)]
    fn try_remove_from_subtree_at_priority_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        target: DrainTarget<'_, N>,
        subtree_mask: u64,
    ) -> *mut Joblet {
        self.try_remove_from_first_leaf(context, target, subtree_mask, false)
    }

    per_instruction_set! {
        /// The drain of our own subtree, which goes on with the rest of the tree when it misses. Out of line, so that a
        /// removal has no stack frame.
        pub(super) fn drain_local(context: &mut ThreadContext<'_, N, S>, target: DrainTarget<'_, N>, subtree_mask: u64) -> *mut Joblet = drain_local_body;
    }

    #[inline(always)]
    fn drain_local_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        target: DrainTarget<'_, N>,
        subtree_mask: u64,
    ) -> *mut Joblet {
        self.try_remove_from_first_leaf(context, target, subtree_mask, true)
    }

    per_instruction_set! {
        /// Scans the other leaves of our own subtree, and goes on with the rest of the tree when they miss too. Only a
        /// miss in the first leaf pays for the stack frame of this function.
        fn drain_local_retry(context: &mut ThreadContext<'_, N, S>, target: DrainTarget<'_, N>, subtree_mask: u64) -> *mut Joblet = drain_local_retry_body;
    }

    #[inline(always)]
    fn drain_local_retry_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        target: DrainTarget<'_, N>,
        subtree_mask: u64,
    ) -> *mut Joblet {
        let joblet = self.try_remove_from_subtree_at_priority_retry(context, target, subtree_mask);

        if likely(!joblet.is_null()) {
            return joblet;
        }

        self.go_on_after_local_miss(context, target)
    }

    /// Goes on with the lower priorities, or with the root scan, after our own subtree missed at one priority.
    ///
    /// It unpacks the target after the drain, so that nothing but the target stays live across that call.
    #[inline(always)]
    fn go_on_after_local_miss(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        target: DrainTarget<'_, N>,
    ) -> *mut Joblet {
        let priority = Self::target_priority(target);

        if Self::IS_SINGLE_SUBTREE {
            return self.try_remove_from_priorities(context, priority + 1);
        }

        let root_mask = self.root().pending_work(priority).load(Acquire);

        // With several domains, the root scan skips our own subtree by itself.
        let root_mask = if Self::IS_MULTI_DOMAIN {
            root_mask
        } else {
            root_mask & !(1 << Self::target_subtree_index(target))
        };

        // This has to stay a jump.
        self.try_remove_from_root(context, priority, root_mask)
    }

    per_instruction_set! {
        /// Clears the empty leaves on the way, and scans the rest of the subtree. Out of line, so that
        /// [`Self::try_remove_from_first_leaf`] has no stack frame.
        fn try_remove_from_subtree_at_priority_retry(context: &mut ThreadContext<'_, N, S>, target: DrainTarget<'_, N>, subtree_mask: u64) -> *mut Joblet = try_remove_from_subtree_at_priority_retry_body;
    }

    #[inline(always)]
    fn try_remove_from_subtree_at_priority_retry_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        target: DrainTarget<'_, N>,
        mut subtree_mask: u64,
    ) -> *mut Joblet {
        let priority = Self::target_priority(target);
        let subtree_index = Self::target_subtree_index(target);
        let subtree = self.target_subtree(target);

        let leaf_lane_mask = lane_and_above_mask(Self::BIAS.leaf_lane(context.descent_bias));
        let joblet_lane_mask = lane_and_above_mask(Self::BIAS.joblet_lane(context.descent_bias));
        // `try_remove_from_first_leaf` counted this removal already.
        let leaf_step_mask = Self::leaf_step_mask(context.descent_residency);

        let mut tried_leaves = 0;

        loop {
            let leaf_bit = scan_bit_from(subtree_mask, leaf_lane_mask);
            let leaf_index =
                leaf_bit.trailing_zeros() + subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE;
            let leaf = self.leaf(leaf_index);

            if let Some((joblet_bit, is_leaf_empty)) =
                Self::try_reserve_joblet_in_leaf(context, leaf, priority, joblet_lane_mask)
            {
                let entry_index =
                    leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE + joblet_bit.trailing_zeros();

                return self.finish_removal(
                    context,
                    subtree,
                    priority,
                    leaf,
                    entry_index,
                    is_leaf_empty,
                    leaf_step_mask,
                );
            }

            // The leaf is empty: clear its stale bit, so that later scans skip it.
            self.clear_work_masks(priority, subtree_index, leaf, leaf_bit);

            tried_leaves |= leaf_bit;
            subtree_mask = subtree.pending_work(priority).load(Acquire) & !tried_leaves;

            if subtree_mask == 0 {
                return ptr::null_mut();
            }
        }
    }

    /// Returns whether to clear the parent bits of a leaf that a removal emptied.
    ///
    /// The clear can wait if the next add of this context will fill the leaf again, and no lower priority has work in
    /// the subtree: the stale bit would send the next removal into an empty drain instead of there. That add then finds
    /// the bit set, and writes to no parent.
    #[inline(always)]
    fn must_clear_work_masks(
        context: &ThreadContext<'_, N, S>,
        subtree: &Subtree<N>,
        priority: u32,
        leaf: &Leaf<N>,
    ) -> bool {
        if !S::DEFER_CACHED_LEAF_CLEAR {
            return true;
        }

        // Relaxed loads are enough for a hint.
        let mut lower_priority_work = 0;
        for lower_priority in priority + 1..N as u32 {
            lower_priority_work |= subtree.pending_work(lower_priority).load(Relaxed);
        }

        !ptr::eq(leaf, context.cached_leaf) || lower_priority_work != 0
    }

    /// Completes a removal: moves the bias, takes the joblet and keeps the entry. Jumps to `finish_removal_slow` when
    /// a leaf ran empty or joblets are spilled.
    #[inline(always)]
    fn finish_removal(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        subtree: &Subtree<N>,
        priority: u32,
        leaf: &Leaf<N>,
        entry_index: u32,
        is_leaf_empty: bool,
        leaf_step_mask: u32,
    ) -> *mut Joblet {
        let must_clear = unlikely(is_leaf_empty)
            && Self::must_clear_work_masks(context, subtree, priority, leaf);

        Self::advance_bias(context, entry_index, leaf_step_mask);

        // This has to stay a jump, so that the caller has no stack frame.
        if unlikely(must_clear || self.has_spilled_work()) {
            let packed_entry = (entry_index << Self::ENTRY_SHIFT)
                | (u32::from(must_clear) << Self::PRIORITY_BITS)
                | priority;

            return self.finish_removal_slow(context, packed_entry);
        }

        let joblet = self.read_entry(entry_index);
        Self::mark_removed(joblet);

        self.keep_released_entry(context, leaf, entry_index);
        joblet
    }

    /// Keeps an entry in one of the caches of the context. When neither holds its leaf, the release cache returns its
    /// entries to the tree and starts again with this leaf.
    ///
    /// Only for when no spilled joblet waits for an entry.
    #[inline(always)]
    fn keep_released_entry(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        leaf: &Leaf<N>,
        entry_index: u32,
    ) {
        let entry_bit = 1 << (entry_index % S::NUM_JOBLETS_PER_LEAF_NODE);

        // The release cache first: drains and steals hit it more than 95% of the time in the measurements of the C++
        // library, and a stolen entry never matches the add cache. The caches never hold the same leaf.
        if S::FREE_ENTRY_RELEASE_CACHE && ptr::eq(leaf, context.release_leaf) {
            context.release_entry_mask |= entry_bit;
            return;
        }

        // The add cache only holds a leaf of our own subtree, so comparing the pointers is enough.
        if ptr::eq(leaf, context.cached_leaf) {
            context.cached_entry_mask |= entry_bit;
            return;
        }

        if S::FREE_ENTRY_RELEASE_CACHE {
            // Return the old run in one read-modify-write, and start a new one in this leaf.
            self.release_entry_run(context.release_leaf, context.release_entry_mask);

            if !S::FREE_ENTRY_CACHE_BY_POINTER {
                context.release_leaf_index = entry_index / S::NUM_JOBLETS_PER_LEAF_NODE;
            }

            context.release_leaf = leaf;
            context.release_entry_mask = entry_bit;
        } else {
            self.release_entry_run(leaf, entry_bit);
        }
    }

    per_instruction_set! {
        /// Completes a removal that has to clear masks or to give its entry to a spilled joblet. The entry, the flag
        /// for the clear and the priority share one argument, for the few registers of Win64.
        ///
        /// Loads the joblet itself: a function that returns one of its parameters keeps it alive in its caller, which
        /// then calls it instead of jumping to it.
        fn finish_removal_slow(context: &mut ThreadContext<'_, N, S>, packed_entry: u32) -> *mut Joblet = finish_removal_slow_body;
    }

    #[inline(always)]
    fn finish_removal_slow_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        packed_entry: u32,
    ) -> *mut Joblet {
        let priority = packed_entry & Self::PRIORITY_MASK;
        let must_clear = packed_entry & (1 << Self::PRIORITY_BITS) != 0;
        let entry_index = packed_entry >> Self::ENTRY_SHIFT;

        let leaf_index = entry_index / S::NUM_JOBLETS_PER_LEAF_NODE;
        let subtree_index = if Self::IS_SINGLE_SUBTREE {
            0
        } else {
            leaf_index / S::NUM_LEAF_NODES_PER_SUBTREE
        };
        let leaf = self.leaf(leaf_index);

        // Before anything can reuse the entry.
        let joblet = self.read_entry(entry_index);
        Self::mark_removed(joblet);

        if must_clear {
            self.clear_work_masks(
                priority,
                subtree_index,
                leaf,
                1 << (leaf_index % S::NUM_LEAF_NODES_PER_SUBTREE),
            );
        }

        // A spilled joblet gets the entry directly, before the free masks show it, so that no other add takes it first.
        // The caches stay out of this while joblets are spilled.
        if unlikely(self.has_spilled_work()) {
            if !self.try_give_entry_to_spilled_joblet(subtree_index, entry_index) {
                self.release_entry_run(leaf, 1 << (entry_index % S::NUM_JOBLETS_PER_LEAF_NODE));
            }
        } else {
            self.keep_released_entry(context, leaf, entry_index);
        }

        joblet
    }

    /// [`Self::drain_local`] without the split, see [`TreeSettings::SPLIT_DRAIN`]. Out of line, so that a removal has
    /// no stack frame.
    #[inline(never)]
    pub(super) fn drain_local_unsplit(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        target: DrainTarget<'_, N>,
        subtree_mask: u64,
    ) -> *mut Joblet {
        let joblet =
            self.try_remove_from_subtree_at_priority_unsplit(context, target, subtree_mask);

        if likely(!joblet.is_null()) {
            return joblet;
        }

        self.go_on_after_local_miss(context, target)
    }

    /// The whole drain of a subtree in one function, see [`TreeSettings::SPLIT_DRAIN`].
    #[inline]
    pub(super) fn try_remove_from_subtree_at_priority_unsplit(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        target: DrainTarget<'_, N>,
        mut subtree_mask: u64,
    ) -> *mut Joblet {
        let priority = Self::target_priority(target);
        let subtree_index = Self::target_subtree_index(target);
        let subtree = self.target_subtree(target);

        // Compute the lane masks once, outside the loop over the leaves.
        let leaf_lane_mask = lane_and_above_mask(Self::BIAS.leaf_lane(context.descent_bias));
        let joblet_lane_mask = lane_and_above_mask(Self::BIAS.joblet_lane(context.descent_bias));
        let leaf_step_mask = Self::count_leaf_residency(context);

        let mut tried_leaves = 0;

        let (leaf_bit, leaf_index, leaf, joblet_bit, is_leaf_empty) = loop {
            let leaf_bit = scan_bit_from(subtree_mask, leaf_lane_mask);
            let leaf_index =
                leaf_bit.trailing_zeros() + subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE;
            let leaf = self.leaf(leaf_index);

            if let Some((joblet_bit, is_leaf_empty)) =
                Self::try_reserve_joblet_in_leaf(context, leaf, priority, joblet_lane_mask)
            {
                break (leaf_bit, leaf_index, leaf, joblet_bit, is_leaf_empty);
            }

            // The leaf is empty: clear its stale bit, so that later scans skip it.
            self.clear_work_masks(priority, subtree_index, leaf, leaf_bit);

            tried_leaves |= leaf_bit;
            subtree_mask = subtree.pending_work(priority).load(Acquire) & !tried_leaves;

            if subtree_mask == 0 {
                return ptr::null_mut();
            }
        };

        if unlikely(is_leaf_empty) && Self::must_clear_work_masks(context, subtree, priority, leaf)
        {
            self.clear_work_masks(priority, subtree_index, leaf, leaf_bit);
        }

        let entry_index = leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE + joblet_bit.trailing_zeros();

        let joblet = self.read_entry(entry_index);
        Self::mark_removed(joblet);

        Self::advance_bias(context, entry_index, leaf_step_mask);

        // Hand the entry to a spilled joblet before it goes back to the free masks.
        if unlikely(self.has_spilled_work()) {
            if self.try_give_entry_to_spilled_joblet(subtree_index, entry_index) {
                return joblet;
            }

            // Return the entry: another thread can claim it at once. The release pairs with the acquire of the next
            // allocation, and with the re-check of a clear. We own the entry, so its free bit is clear.
            if unlikely(fetch_set_owned_bits(&leaf.free_joblets, joblet_bit) == 0) {
                // The leaf was full until now: publish it, and do not guard that with a load.
                self.publish_free_leaf(subtree, subtree_index, leaf_bit);
            }
        } else {
            self.keep_released_entry(context, leaf, entry_index);
        }

        joblet
    }

    per_instruction_set! {
        /// Steals a run of joblets from one leaf of another subtree: returns one, and moves the rest to our own subtree.
        ///
        /// Returns null if the leaf has too few of them, or if other threads took them first. Out of line, so that the
        /// root scan keeps its registers.
        pub(super) fn try_bulk_steal_from_subtree(context: &mut ThreadContext<'_, N, S>, victim_subtree_index: u32, priority: u32, subtree_mask: u64) -> *mut Joblet = try_bulk_steal_from_subtree_body;
    }

    #[inline(always)]
    fn try_bulk_steal_from_subtree_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        victim_subtree_index: u32,
        priority: u32,
        subtree_mask: u64,
    ) -> *mut Joblet {
        joblet_assert!(
            victim_subtree_index != context.subtree_index,
            "a bulk steal moves joblets between two subtrees"
        );

        // The leaf that the ordinary drain would pick.
        let leaf_lane_mask = lane_and_above_mask(Self::BIAS.leaf_lane(context.descent_bias));
        let leaf_bit = scan_bit_from(subtree_mask, leaf_lane_mask);
        let leaf_index =
            leaf_bit.trailing_zeros() + victim_subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE;
        let leaf = self.leaf(leaf_index);

        let leaf_mask = leaf.pending_work(priority).load(Acquire);

        if !has_at_least_bits::<BULK_STEAL_MIN_JOBLETS>(leaf_mask) {
            // Too few joblets to pay for the move: leave them to the ordinary drain.
            return ptr::null_mut();
        }

        let joblet_lane_mask = lane_and_above_mask(Self::BIAS.joblet_lane(context.descent_bias));
        let wanted_mask = scan_bits_from(leaf_mask, joblet_lane_mask, BULK_STEAL_MAX_JOBLETS);

        // Reserve the run, with acquire like a single joblet.
        let old_leaf_mask = leaf.pending_work(priority).fetch_and(!wanted_mask, Acquire);
        let stolen_mask = old_leaf_mask & wanted_mask;

        if unlikely(stolen_mask == 0) {
            // Other threads took the run first.
            return ptr::null_mut();
        }

        if unlikely(old_leaf_mask & !wanted_mask == 0) {
            self.clear_work_masks(priority, victim_subtree_index, leaf, leaf_bit);
        }

        let first_entry_index = leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE;

        // Return the first stolen joblet from our lane on, and move the others.
        let returned_bit = scan_bit_from(stolen_mask, joblet_lane_mask);
        let entry_index = first_entry_index + returned_bit.trailing_zeros();
        let joblet = self.read_entry(entry_index);

        // Move the others one by one through our free entries. The ones that find no room stay where they are. The
        // entries of the victim are still ours, so nobody overwrites the joblets that we read there.
        let mut unseated_mask = stolen_mask & !returned_bit;
        self.seat_stolen_joblets(context, first_entry_index, &mut unseated_mask, priority);

        if unlikely(unseated_mask != 0) {
            // Our subtree is full: publish the joblets that are left in their old entries, and keep these out of the
            // release below.
            self.publish_work_masks(leaf, leaf_index, unseated_mask, priority);
        }

        // Only this joblet leaves the tree: the ones that moved are still in it.
        Self::mark_removed(joblet);

        // Return all the entries that are empty now in one read-modify-write, and leave both entry caches alone.
        self.release_entry_run(leaf, stolen_mask & !unseated_mask);

        // Disarm after one steal: the next contention arms it again.
        context.bulk_steal_armed = 0;
        Self::advance_bias(context, entry_index, 0);

        joblet
    }

    /// Moves the joblets of `unseated_mask`, in a leaf whose entries start at `first_entry_index`, into free entries of
    /// our own subtree, and clears their bits. Never borrows, evicts or spills, because the joblets that find no room
    /// still have their old entries.
    #[inline]
    fn seat_stolen_joblets(
        &self,
        context: &ThreadContext<'_, N, S>,
        first_entry_index: u32,
        unseated_mask: &mut u64,
        priority: u32,
    ) {
        if unlikely(*unseated_mask == 0) {
            return;
        }

        let subtree_index = context.subtree_index;
        let leaf_lane = Self::BIAS.leaf_lane(context.allocation_hint);
        let joblet_lane_mask = lane_and_above_mask(Self::BIAS.joblet_lane(context.allocation_hint));

        // The leaf of the hint first.
        let mut leaf_index = subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE + leaf_lane;
        let mut reserved_mask = Self::try_reserve_free_entries(
            self.leaf(leaf_index),
            joblet_lane_mask,
            unseated_mask.count_ones(),
        );
        let mut tried_leaves = 0;

        loop {
            if reserved_mask != 0 {
                let mut remaining_mask = reserved_mask;

                while remaining_mask != 0 {
                    let joblet =
                        self.read_entry(first_entry_index + unseated_mask.trailing_zeros());
                    let seat_index =
                        leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE + remaining_mask.trailing_zeros();

                    self.write_entry(seat_index, joblet);

                    *unseated_mask &= *unseated_mask - 1;
                    remaining_mask &= remaining_mask - 1;
                }

                // Publish the whole run in one read-modify-write.
                if fetch_set_owned_bits(self.leaf(leaf_index).pending_work(priority), reserved_mask)
                    == 0
                {
                    self.publish_work_masks_above_leaf_in_place(leaf_index, priority);
                }

                if *unseated_mask == 0 {
                    return;
                }
            }

            if tried_leaves == 0 {
                // The leaf of the hint could not take them all: clear its free bit before the scan of the others.
                tried_leaves = 1 << leaf_lane;
                self.clear_free_leaf_mask(subtree_index, self.leaf(leaf_index), tried_leaves);
            }

            (leaf_index, reserved_mask) = self.try_reserve_free_entries_by_scan(
                subtree_index,
                leaf_lane,
                joblet_lane_mask,
                unseated_mask.count_ones(),
                &mut tried_leaves,
            );

            if reserved_mask == 0 {
                return; // Our subtree is full.
            }
        }
    }
}
