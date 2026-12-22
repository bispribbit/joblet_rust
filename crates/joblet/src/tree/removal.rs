// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Removals: the priority walk, the root scan, and the queries.
//!
//! See `descent_and_tail_calls.md`, `steal_order_policies.md` and `multi_domain_tree.md` in `docs/details` of the C++
//! library.

use core::marker::PhantomData;
use core::ptr;

use super::add::invalid_context_trap;
use super::{INVALID_INDEX, Tree};
use crate::bits::{has_at_least_bits, lane_and_above_mask, scan_bit_from};
use crate::joblet::{Handle, Joblet};
use crate::node::Subtree;
use crate::settings::TreeSettings;
use crate::sync::{Acquire, Relaxed, fence, likely, unlikely};
use crate::thread_context::ThreadContext;

/// A subtree with work is worth a bulk steal when it has that many leaves with work.
pub(super) const BULK_STEAL_MIN_LEAVES: u32 = 8;

/// The subtree and the priority that a drain works on.
///
/// Four arguments go in registers on Win64, and the drains need three of them, so this is one word there. Elsewhere
/// it carries the address of the subtree too, which saves computing it again.
#[derive(Clone, Copy)]
pub(super) struct DrainTarget<'tree, const N: usize> {
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    subtree: &'tree Subtree<N>,
    packed_index_and_priority: u32,
    _subtree: PhantomData<&'tree Subtree<N>>,
}

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    /// The bits of a priority in a packed word: in a [`DrainTarget`], and in the argument of `finish_removal_slow`.
    pub(super) const PRIORITY_BITS: u32 = (N as u32 - 1).bit_width();
    pub(super) const PRIORITY_MASK: u32 = (1 << Self::PRIORITY_BITS) - 1;

    #[inline(always)]
    #[expect(
        clippy::unused_self,
        reason = "the lifetime of the target is the one of the tree"
    )]
    pub(super) const fn drain_target<'tree>(
        &'tree self,
        #[cfg_attr(
            all(windows, target_arch = "x86_64"),
            expect(unused_variables, reason = "see DrainTarget")
        )]
        subtree: &'tree Subtree<N>,
        subtree_index: u32,
        priority: u32,
    ) -> DrainTarget<'tree, N> {
        DrainTarget {
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            subtree,
            packed_index_and_priority: (subtree_index << Self::PRIORITY_BITS) | priority,
            _subtree: PhantomData,
        }
    }

    #[inline(always)]
    pub(super) const fn target_priority(target: DrainTarget<'_, N>) -> u32 {
        target.packed_index_and_priority & Self::PRIORITY_MASK
    }

    #[inline(always)]
    pub(super) const fn target_subtree_index(target: DrainTarget<'_, N>) -> u32 {
        if Self::IS_SINGLE_SUBTREE {
            0
        } else {
            target.packed_index_and_priority >> Self::PRIORITY_BITS
        }
    }

    #[inline(always)]
    #[cfg_attr(
        not(all(windows, target_arch = "x86_64")),
        expect(
            clippy::missing_const_for_fn,
            clippy::unused_self,
            reason = "the target holds the address"
        )
    )]
    pub(super) fn target_subtree<'tree>(
        &'tree self,
        target: DrainTarget<'tree, N>,
    ) -> &'tree Subtree<N> {
        #[cfg(all(windows, target_arch = "x86_64"))]
        return self.subtree(Self::target_subtree_index(target));
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        return target.subtree;
    }

    /// Loads a mask of the priority walk, relaxed or with acquire: see [`TreeSettings::RELAXED_PRIORITY_WALK`].
    #[inline(always)]
    fn load_for_walk(mask: &crate::sync::AtomicU64) -> u64 {
        mask.load(if S::RELAXED_PRIORITY_WALK {
            Relaxed
        } else {
            Acquire
        })
    }

    /// Tries to remove one joblet of the most important priority that has any.
    ///
    /// Looks in the home subtree of the context first at every priority, and then in the others. A miss is best
    /// effort: another thread can win every joblet that this one saw. A call that overlaps no other never misses a
    /// joblet that was added before it, so the usual protocol to park is safe: announce, fence, try once more, sleep.
    ///
    /// The order of the priorities is strict, except for one call in
    /// [`STARVED_REMOVAL_PERIOD`](TreeSettings::STARVED_REMOVAL_PERIOD).
    ///
    /// # Panics
    /// If the context is bound to another tree.
    #[inline]
    pub fn try_remove(&self, context: &mut ThreadContext<'_, N, S>) -> Option<S::Handle> {
        S::Handle::from_raw(self.try_remove_raw(context))
    }

    #[inline(always)]
    fn try_remove_raw(&self, context: &mut ThreadContext<'_, N, S>) -> *mut Joblet {
        if !self.is_bound(context) {
            return invalid_context_trap();
        }

        // Serve a lower priority now and then. This is a jump too, so that a removal has no stack frame.
        if S::STARVED_REMOVAL_PERIOD != 0 {
            context.starved_removal.countdown -= 1;

            if unlikely(context.starved_removal.countdown == 0) {
                return self.try_remove_starved(context);
            }
        }

        // Start in our own subtree to stay local. The walk hands over to the root scan when more important work is
        // elsewhere, and to the spill lists when every priority reads empty.
        self.try_remove_from_subtree(context, Self::subtree_index_of_context(context))
    }

    /// Walks the priorities, and hands over to a cold path as soon as one has work. Every hand-over is a jump.
    ///
    /// Unrolled, so that every priority has its own branches and constant offsets, and always inlined, so that a
    /// removal is one function without a stack frame.
    #[inline(always)]
    pub(super) fn try_remove_from_subtree(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        subtree_index: u32,
    ) -> *mut Joblet {
        let subtree = self.subtree(subtree_index);

        unroll_priorities!(N, 0, |PRIORITY| {
            let subtree_mask = Self::load_for_walk(subtree.pending_work(PRIORITY));

            if unlikely(subtree_mask != 0) {
                if S::RELAXED_PRIORITY_WALK {
                    // Pairs the relaxed load with the release of the publish. A miss skips this fence, and so does the
                    // root scan, which loads the mask of each subtree again with acquire.
                    fence(Acquire);
                }

                let target = self.drain_target(subtree, subtree_index, PRIORITY);

                // Hand over the mask as well, so that the drain does not load it again.
                return if S::SPLIT_DRAIN {
                    self.drain_local(context, target, subtree_mask)
                } else {
                    self.drain_local_unsplit(context, target, subtree_mask)
                };
            }

            // Our subtree has no work at this priority: look at the others.
            if !Self::IS_SINGLE_SUBTREE {
                let root_mask = Self::load_for_walk(self.root().pending_work(PRIORITY));

                // Test the whole mask first, so that the common case of an empty one does not compute our own bit.
                if unlikely(root_mask != 0) {
                    if Self::IS_MULTI_DOMAIN {
                        // The bit of our own domain may stand for another subtree of it: the root scan finds out,
                        // clears stale bits and skips our own subtree.
                        return self.try_remove_from_root(context, PRIORITY, root_mask);
                    }

                    let subtree_bit = 1 << subtree_index;

                    // Our subtree is empty, so its root bit is stale. A cold function clears it.
                    if unlikely(root_mask & subtree_bit != 0) {
                        return self.clear_root_work_mask_and_retry(
                            context,
                            PRIORITY,
                            subtree_index,
                        );
                    }

                    // Another subtree has work at this priority, and our own bit is not in the mask.
                    return self.try_remove_from_root(context, PRIORITY, root_mask);
                }
            }
        });

        // Every priority reads empty across the tree: skip the root scan and look at the spill lists.
        self.try_remove_spilled_joblet_on_miss(context)
    }

    per_instruction_set! {
        /// Clears the stale root bit of our empty subtree, and goes on: with the root scan when other subtrees have
        /// work at this priority, or else with the walk from the start.
        ///
        /// Out of line, so that a removal has no stack frame and saves no registers.
        fn clear_root_work_mask_and_retry(context: &mut ThreadContext<'_, N, S>, priority: u32, subtree_index: u32) -> *mut Joblet = clear_root_work_mask_and_retry_body;
    }

    #[inline(always)]
    fn clear_root_work_mask_and_retry_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority: u32,
        subtree_index: u32,
    ) -> *mut Joblet {
        self.clear_set_root_work_mask(priority, subtree_index, self.subtree(subtree_index));

        let other_subtrees =
            Self::load_for_walk(self.root().pending_work(priority)) & !(1 << subtree_index);

        if unlikely(other_subtrees != 0) {
            return self.try_remove_from_root(context, priority, other_subtrees);
        }

        self.try_remove_from_subtree(context, subtree_index)
    }

    /// Drains one subtree at one priority, with the variant of the settings.
    #[inline(always)]
    pub(super) fn drain_subtree(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        subtree: &Subtree<N>,
        subtree_index: u32,
        priority: u32,
        subtree_mask: u64,
    ) -> *mut Joblet {
        let target = self.drain_target(subtree, subtree_index, priority);

        if S::SPLIT_DRAIN {
            self.try_remove_from_subtree_at_priority(context, target, subtree_mask)
        } else {
            self.try_remove_from_subtree_at_priority_unsplit(context, target, subtree_mask)
        }
    }

    /// Moves a run of joblets to our own subtree instead of one, if this thread lost a race since its last bulk steal
    /// and the subtree is another one with enough work.
    #[inline(always)]
    fn try_bulk_steal(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        subtree_index: u32,
        priority: u32,
        subtree_mask: u64,
    ) -> *mut Joblet {
        // Compare with our own subtree here, because the root scan looks at it too: its bit is back in the masks that
        // are loaded below the first priority.
        if S::NUM_LEAF_NODES_PER_SUBTREE >= BULK_STEAL_MIN_LEAVES
            && context.bulk_steal_armed != 0
            && subtree_index != context.subtree_index
            && has_at_least_bits::<BULK_STEAL_MIN_LEAVES>(subtree_mask)
            && !self.has_spilled_work()
        {
            return self.try_bulk_steal_from_subtree(
                context,
                subtree_index,
                priority,
                subtree_mask,
            );
        }

        ptr::null_mut()
    }

    /// Scans the subtrees of `root_mask` at one priority, from the lane up. For trees of one domain.
    #[inline(always)]
    pub(super) fn try_remove_from_root_at_priority(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority: u32,
        mut root_mask: u64,
        subtree_lane_mask: u64,
    ) -> *mut Joblet {
        while root_mask != 0 {
            // The next subtree from our lane on. It wraps to the lowest one when there is none left above.
            let subtree_bit = scan_bit_from(root_mask, subtree_lane_mask);
            let subtree_index = subtree_bit.trailing_zeros();
            let subtree = self.subtree(subtree_index);

            // Load the mask here so that a stale root bit is cleared before the drain.
            let subtree_mask = subtree.pending_work(priority).load(Acquire);

            // The root bit is stale: clear it here.
            if unlikely(subtree_mask == 0) {
                self.clear_root_work_mask(priority, subtree_index, subtree);
            } else {
                let joblet = self.try_bulk_steal(context, subtree_index, priority, subtree_mask);
                if !joblet.is_null() {
                    return joblet;
                }

                let joblet =
                    self.drain_subtree(context, subtree, subtree_index, priority, subtree_mask);
                if !joblet.is_null() {
                    return joblet;
                }
            }

            // Go on with the next subtree in our own copy of the mask.
            root_mask &= !subtree_bit;
        }

        ptr::null_mut()
    }

    per_instruction_set! {
        /// Scans the other subtrees from `start_priority` down. The caller found every priority above it empty.
        ///
        /// A starved removal is the exception: it comes here for a priority that waits behind another one, and with the
        /// bit of our own subtree still in `start_root_mask`.
        pub(super) fn try_remove_from_root(context: &mut ThreadContext<'_, N, S>, start_priority: u32, start_root_mask: u64) -> *mut Joblet = try_remove_from_root_body;
    }

    #[inline(always)]
    fn try_remove_from_root_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        start_priority: u32,
        start_root_mask: u64,
    ) -> *mut Joblet {
        if Self::IS_MULTI_DOMAIN {
            return self.try_remove_from_lane_domain(context, start_priority, start_root_mask);
        }

        let mut subtree_lane_mask =
            lane_and_above_mask(Self::BIAS.subtree_lane(context.descent_bias));
        let mut root_mask = start_root_mask;
        let mut priority = start_priority;

        loop {
            let joblet = self.try_remove_from_root_at_priority(
                context,
                priority,
                root_mask,
                subtree_lane_mask,
            );
            if !joblet.is_null() {
                return joblet;
            }

            priority += 1;
            if priority >= N as u32 {
                break;
            }

            root_mask = self.root().pending_work(priority).load(Acquire);

            // Our own subtree was not checked at the lower priorities, and it is the warmest: start with it.
            subtree_lane_mask = lane_and_above_mask(context.subtree_index);
        }

        // This has to stay a jump.
        self.try_remove_spilled_joblet_on_miss(context)
    }

    /// Splits a subtree lane into its domain and its place there. A lane past the last subtree wraps to 0.
    #[inline(always)]
    pub(super) fn decode_bias_lanes(&self, descent_bias: u32) -> (u32, u32) {
        let subtree_lane = Self::BIAS.subtree_lane(descent_bias);
        let subtree_index = if subtree_lane < self.nodes.num_subtrees {
            subtree_lane
        } else {
            0
        };
        let domain_map = self.domain_map_of(subtree_index);

        (
            domain_map >> super::DOMAIN_MAP_SHIFT,
            domain_map & super::DOMAIN_LOCAL_MASK,
        )
    }

    /// Splits the subtree lane of a context, through its cache of the last one: that saves a load of the domain map
    /// when repeated steals stay in one lane.
    ///
    /// The high 16 bits of the cache hold the subtree, and the low 16 bits its entry in the domain map.
    #[inline(always)]
    fn decode_context_lanes(&self, context: &mut ThreadContext<'_, N, S>) -> (u32, u32) {
        let subtree_lane = Self::BIAS.subtree_lane(context.descent_bias);
        let subtree_index = if subtree_lane < self.nodes.num_subtrees {
            subtree_lane
        } else {
            0
        };

        let cached_lane = context.lane_domain_cache;

        // A branch and not a select, so that a hit skips the load of the table.
        let domain_map = if likely(cached_lane >> 16 == subtree_index) {
            cached_lane & 0xFFFF
        } else {
            let domain_map = self.domain_map_of(subtree_index);
            context.lane_domain_cache = (subtree_index << 16) | domain_map;
            domain_map
        };

        (
            domain_map >> super::DOMAIN_MAP_SHIFT,
            domain_map & super::DOMAIN_LOCAL_MASK,
        )
    }

    /// Tries the first subtree from the lane on in the domain of the lane, with few live registers, and leaves
    /// everything else to [`Self::try_remove_from_domains_slow`]: a miss, a stale bit, our own subtree, and an armed
    /// bulk steal.
    #[inline(always)]
    fn try_remove_from_lane_domain(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority: u32,
        root_mask: u64,
    ) -> *mut Joblet {
        let (lane_domain_index, lane_local_index) = self.decode_context_lanes(context);

        if likely(root_mask & (1 << lane_domain_index) != 0 && context.bulk_steal_armed == 0) {
            // This is `lane_domain_index`, but it depends on the root mask, so that the processor does not load the
            // shared mask of the domain ahead of time when its root bit is clear. That load cost 6% to 9% on Zen+ in
            // the C++ library.
            let domain_index =
                (root_mask & lane_and_above_mask(lane_domain_index)).trailing_zeros();
            let domain_mask = self
                .domain(domain_index)
                .pending_work(priority)
                .load(Acquire);

            if likely(domain_mask != 0) {
                let local_bit = scan_bit_from(domain_mask, lane_and_above_mask(lane_local_index));
                let subtree_index =
                    self.first_subtree_of(lane_domain_index) + local_bit.trailing_zeros();

                let joblet = self.try_remove_from_other_subtree(context, priority, subtree_index);
                if likely(!joblet.is_null()) {
                    return joblet;
                }
            }
        }

        self.try_remove_from_domains_slow(context, priority, root_mask)
    }

    /// Drains a subtree at one priority, unless it is our own, which the caller drained.
    #[inline(always)]
    fn try_remove_from_other_subtree(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority: u32,
        subtree_index: u32,
    ) -> *mut Joblet {
        if unlikely(subtree_index == context.subtree_index) {
            return ptr::null_mut();
        }

        let subtree = self.subtree(subtree_index);
        let subtree_mask = subtree.pending_work(priority).load(Acquire);

        if unlikely(subtree_mask == 0) {
            return ptr::null_mut();
        }

        self.drain_subtree(context, subtree, subtree_index, priority, subtree_mask)
    }

    per_instruction_set! {
        /// The whole root scan of a tree of several domains. Out of line, so that the fast path pays for no stack
        /// frame.
        fn try_remove_from_domains_slow(context: &mut ThreadContext<'_, N, S>, start_priority: u32, start_root_mask: u64) -> *mut Joblet = try_remove_from_domains_slow_body;
    }

    #[inline(always)]
    fn try_remove_from_domains_slow_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        start_priority: u32,
        start_root_mask: u64,
    ) -> *mut Joblet {
        // The caller drained our own subtree at this priority.
        let own_subtree_index = context.subtree_index;

        self.try_remove_from_domains(context, start_priority, start_root_mask, own_subtree_index)
    }

    /// Scans the domains from `start_priority` down, without `excluded_subtree_index` at that first priority.
    ///
    /// The first priority starts at the lanes of the bias. Always inlined, because this takes more arguments than Win64
    /// passes in registers.
    #[inline(always)]
    pub(super) fn try_remove_from_domains(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        start_priority: u32,
        start_root_mask: u64,
        mut excluded_subtree_index: u32,
    ) -> *mut Joblet {
        let own_subtree_index = context.subtree_index;
        let (mut lane_domain_index, mut lane_local_index) = self.decode_context_lanes(context);

        let mut root_mask = start_root_mask;
        let mut priority = start_priority;

        loop {
            let lane_domain_bit = 1 << lane_domain_index;

            // The domain of the lane first: its tables do not wait for the root mask.
            if likely(root_mask & lane_domain_bit != 0) {
                // See `try_remove_from_lane_domain`.
                let domain_index =
                    (root_mask & lane_and_above_mask(lane_domain_index)).trailing_zeros();

                root_mask &= !lane_domain_bit;

                let domain_mask = self
                    .domain(domain_index)
                    .pending_work(priority)
                    .load(Acquire);

                if likely(domain_mask != 0) {
                    let joblet = self.try_remove_from_domain_at_priority(
                        context,
                        priority,
                        lane_domain_index,
                        domain_mask,
                        lane_and_above_mask(lane_local_index),
                        excluded_subtree_index,
                    );
                    if !joblet.is_null() {
                        return joblet;
                    }
                } else if self.root().pending_work(priority).load(Relaxed) & lane_domain_bit != 0 {
                    // The root bit is stale.
                    self.clear_top_work_mask(priority, lane_domain_index);
                }
            }

            let joblet = self.try_remove_from_domains_at_priority(
                context,
                priority,
                root_mask,
                (lane_domain_index, lane_local_index),
                excluded_subtree_index,
            );
            if !joblet.is_null() {
                return joblet;
            }

            priority += 1;
            if priority >= N as u32 {
                break;
            }

            root_mask = self.root().pending_work(priority).load(Acquire);

            // Below the first priority, start with our own domain and our own subtree.
            lane_domain_index = self.domain_of(own_subtree_index);
            lane_local_index = self.local_of(own_subtree_index);
            excluded_subtree_index = INVALID_INDEX;
        }

        // This has to stay a jump.
        self.try_remove_spilled_joblet_on_miss(context)
    }

    /// Scans the domains of `root_mask` at one priority, from the lanes up, and clears stale bits on the way.
    #[inline(always)]
    pub(super) fn try_remove_from_domains_at_priority(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority: u32,
        mut root_mask: u64,
        (lane_domain_index, lane_local_index): (u32, u32),
        excluded_subtree_index: u32,
    ) -> *mut Joblet {
        let domain_lane_mask = lane_and_above_mask(lane_domain_index);

        while root_mask != 0 {
            let domain_bit = scan_bit_from(root_mask, domain_lane_mask);
            let domain_index = domain_bit.trailing_zeros();

            root_mask &= !domain_bit;

            let domain_mask = self
                .domain(domain_index)
                .pending_work(priority)
                .load(Acquire);

            if unlikely(domain_mask == 0) {
                // The root bit is stale: clear it if it is still set.
                if self.root().pending_work(priority).load(Relaxed) & domain_bit != 0 {
                    self.clear_top_work_mask(priority, domain_index);
                }

                continue;
            }

            let local_lane = if domain_index == lane_domain_index {
                lane_local_index
            } else {
                0
            };

            let joblet = self.try_remove_from_domain_at_priority(
                context,
                priority,
                domain_index,
                domain_mask,
                lane_and_above_mask(local_lane),
                excluded_subtree_index,
            );
            if !joblet.is_null() {
                return joblet;
            }
        }

        ptr::null_mut()
    }

    /// Scans the subtrees of `domain_mask` in one domain at one priority, from the lane up, and clears stale bits on
    /// the way.
    #[inline(always)]
    fn try_remove_from_domain_at_priority(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority: u32,
        domain_index: u32,
        mut domain_mask: u64,
        local_lane_mask: u64,
        excluded_subtree_index: u32,
    ) -> *mut Joblet {
        let first_subtree_index = self.first_subtree_of(domain_index);

        while domain_mask != 0 {
            let local_bit = scan_bit_from(domain_mask, local_lane_mask);
            let subtree_index = first_subtree_index + local_bit.trailing_zeros();

            domain_mask &= !local_bit;

            // Load the mask here so that a stale bit is cleared before the drain.
            let subtree = self.subtree(subtree_index);
            let subtree_mask = subtree.pending_work(priority).load(Acquire);

            if unlikely(subtree_mask == 0) {
                self.clear_root_work_mask(priority, subtree_index, subtree);
                continue;
            }

            if subtree_index == excluded_subtree_index {
                // The caller drained our own subtree already.
                continue;
            }

            let joblet = self.try_bulk_steal(context, subtree_index, priority, subtree_mask);
            if !joblet.is_null() {
                return joblet;
            }

            let joblet =
                self.drain_subtree(context, subtree, subtree_index, priority, subtree_mask);
            if !joblet.is_null() {
                return joblet;
            }
        }

        ptr::null_mut()
    }

    /// Goes on at `start_priority` after the drain of a tree of one subtree missed, for example on a stale bit that
    /// [`TreeSettings::DEFER_CACHED_LEAF_CLEAR`] left.
    ///
    /// It walks the lower priorities, so that a thread does not miss work before it parks. Out of line, so that its
    /// callers have no stack frame.
    #[inline(never)]
    pub(super) fn try_remove_from_priorities(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        start_priority: u32,
    ) -> *mut Joblet {
        let subtree = self.subtree(0);

        for priority in start_priority..N as u32 {
            let subtree_mask = subtree.pending_work(priority).load(Acquire);

            if subtree_mask != 0 {
                let joblet = self.drain_subtree(context, subtree, 0, priority, subtree_mask);

                if !joblet.is_null() {
                    return joblet;
                }
            }
        }

        // This has to stay a jump.
        self.try_remove_spilled_joblet_on_miss(context)
    }

    /// Returns true if the tree has resident or spilled work at a priority, as far as this thread can tell.
    ///
    /// Relaxed loads are enough: a query orders no data, and a removal or a boost that follows synchronizes on its own.
    /// The spilled joblets need their own look, because they set no bit in the work masks.
    #[inline(always)]
    fn has_work_at(&self, priority: u32) -> bool {
        if Self::IS_SINGLE_SUBTREE {
            let subtree = self.subtree(0);

            subtree.pending_work(priority).load(Relaxed) != 0
                || subtree.num_spilled(priority).load(Relaxed) != 0
        } else {
            self.root().pending_work(priority).load(Relaxed) != 0
                || self.root().spilled_at(priority).load(Relaxed) != 0
        }
    }

    /// Returns true if the tree has work at a priority of `priority_mask`, where bit P is priority P.
    ///
    /// Read-only and best effort. It may return true for work that is gone: a removal then clears that trace, so a
    /// loop on this has to call [`try_remove`](Self::try_remove).
    #[inline]
    pub fn contains(&self, priority_mask: u32) -> bool {
        let mut remaining_mask = priority_mask & Self::ALL_PRIORITIES_MASK;

        while remaining_mask != 0 {
            if self.has_work_at(remaining_mask.trailing_zeros()) {
                return true;
            }

            remaining_mask &= remaining_mask - 1;
        }

        false
    }

    /// Returns true if the tree has no work.
    ///
    /// Read-only and best effort, like [`contains`](Self::contains): another thread may hold a joblet on its way from
    /// one place of the tree to another.
    #[inline]
    pub fn is_empty(&self) -> bool {
        // The work masks first, so that a tree with work leaves the line of the spilled masks alone. Relaxed loads are
        // enough, see `has_work_at`.
        unroll_priorities!(N, 0, |PRIORITY| {
            let pending_work = if Self::IS_SINGLE_SUBTREE {
                self.subtree(0).pending_work(PRIORITY)
            } else {
                self.root().pending_work(PRIORITY)
            };

            if pending_work.load(Relaxed) != 0 {
                return false;
            }
        });

        // These are all on one line, so combine them before a single branch.
        let mut spilled_children = 0;

        unroll_priorities!(N, 0, |PRIORITY| {
            spilled_children |= self.spilled_children(PRIORITY);
        });

        spilled_children == 0
    }

    /// Returns true if the tree has work that is more important than `priority`: at a lower number.
    ///
    /// Read-only and best effort, like [`contains`](Self::contains). A long job can poll it with its own priority to
    /// find out whether to yield. Pass `N` to look at every priority.
    #[inline]
    pub fn contains_below(&self, priority: u32) -> bool {
        joblet_assert!(priority as usize <= N, "priority out of range");

        (0..priority.min(N as u32))
            .any(|more_important_priority| self.has_work_at(more_important_priority))
    }
}
