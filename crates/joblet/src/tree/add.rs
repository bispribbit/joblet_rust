// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Adds: into a cached entry, into a free entry of our own subtree, into one that another subtree lends, and into a
//! full tree.
//!
//! See `free_entry_cache.md`, `batch_add.md` and `descent_and_tail_calls.md` in `docs/details` of the C++ library.

use super::{INVALID_INDEX, Tree, work_masks::AddResult};
use crate::bits::lane_and_above_mask;
use crate::joblet::{Handle, Joblet};
use crate::settings::TreeSettings;
use crate::sync::{likely, unlikely};
use crate::thread_context::ThreadContext;

/// Panics because a context is bound to another tree.
///
/// It returns, and an unknown pointer, as far as the compiler knows. Otherwise a hot caller would *call* it and need a
/// stack frame for that, where it now ends on a jump. It panics in release builds too, before the call can corrupt the
/// state of a tree.
#[cold]
#[inline(never)]
pub(super) fn invalid_context_trap() -> *mut Joblet {
    assert!(
        !core::hint::black_box(true),
        "the context is not bound to this tree"
    );

    core::hint::black_box(core::ptr::null_mut())
}

/// [`invalid_context_trap`] for a caller that returns the result of an add.
#[cold]
#[inline(never)]
fn invalid_context_trap_for_add<S: TreeSettings, const N: usize>(
    tree: &Tree<N, S>,
) -> AddResult<S> {
    assert!(
        !core::hint::black_box(true),
        "the context is not bound to this tree"
    );

    tree.finish_add()
}

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    /// Returns true unless the context is bound to another tree.
    ///
    /// With [`ContextValidation::unchecked`](crate::ContextValidation::unchecked) this is an assert, and true.
    #[inline(always)]
    pub(super) fn is_bound(&self, context: &ThreadContext<'_, N, S>) -> bool {
        let is_bound = core::ptr::eq(self, context.tree);

        if S::CONTEXT_VALIDATION.is_checked() {
            return likely(is_bound);
        }

        joblet_assert!(is_bound, "the context is not bound to this tree");
        true
    }

    /// [`Self::is_bound`] for calls that are not hot.
    pub(super) fn assert_bound(&self, context: &ThreadContext<'_, N, S>) {
        assert!(
            self.is_bound(context),
            "the context is not bound to this tree"
        );
    }

    /// Returns the home subtree of a context, a constant with one subtree.
    #[inline(always)]
    pub(super) const fn subtree_index_of_context(context: &ThreadContext<'_, N, S>) -> u32 {
        if Self::IS_SINGLE_SUBTREE {
            0
        } else {
            context.subtree_index
        }
    }

    /// Claims a joblet for this tree. Checks that it is in none, in debug builds.
    #[inline(always)]
    fn assert_not_added(joblet: *mut Joblet) {
        if crate::HAS_ASSERT_CHECKS {
            // SAFETY: the caller of the add vouches for the joblet.
            let was_marked = unsafe { (*S::Handle::joblet_of(joblet)).try_mark_added() };

            assert!(
                was_marked,
                "a joblet that was added is already in a tree, or was freed"
            );
        }
    }

    /// Lets a joblet that leaves the tree be added again.
    #[inline(always)]
    pub(super) fn mark_removed(joblet: *mut Joblet) {
        if crate::HAS_ASSERT_CHECKS && !joblet.is_null() {
            // SAFETY: the joblets in the tree are alive, and this one is ours now.
            unsafe { (*S::Handle::joblet_of(joblet)).mark_not_added() };
        }
    }

    /// Adds a joblet at a priority, 0 the most important.
    ///
    /// Never fails: a tree without a free entry evicts a less important joblet onto a list, or puts this one there,
    /// and gives them entries as others free up. Removals look at these lists too, in no particular order within a
    /// priority.
    ///
    /// See [`Joblet`] for how to make the handle from a job.
    ///
    /// Returns nothing, or the [`IdleMask`](crate::IdleMask) when the settings of the tree ask for it. In that case
    /// every add ends on a full barrier. Otherwise a caller with its own event count needs a `SeqCst` fence between
    /// the add and the load of that event count, on x86-64 too.
    ///
    /// # Panics
    /// If the context is bound to another tree.
    ///
    /// # Safety
    /// * `priority` must be less than `N`.
    /// * The joblet must stay alive and at its address until a removal returns it, and be in no tree already.
    /// * Any thread that uses this tree may get the joblet, so whatever its user does with it there must be sound.
    #[inline]
    pub unsafe fn add(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        joblet: S::Handle,
        priority: u32,
    ) -> AddResult<S> {
        if !self.is_bound(context) {
            return invalid_context_trap_for_add(self);
        }

        joblet_assert!((priority as usize) < N, "priority out of range");

        let joblet = joblet.into_raw();
        Self::assert_not_added(joblet);

        // Spend a cached entry only after the validation of the context, so that a call with a foreign context never
        // writes into a leaf of another tree.
        let cached_entry_mask = context.cached_entry_mask;

        if unlikely(cached_entry_mask == 0) {
            // This has to stay a jump, so that an add has no stack frame.
            return self.add_with_empty_cache(context, joblet, priority);
        }

        let remaining_mask = cached_entry_mask & (cached_entry_mask - 1);
        context.cached_entry_mask = remaining_mask;

        // Isolate the lowest set bit with XOR, which avoids a shift by `trailing_zeros`.
        let joblet_bit = cached_entry_mask ^ remaining_mask;

        // SAFETY: the context owns this entry, and `cached_leaf_entries` is the first one of its leaf. The store
        // comes before the atomic so that it issues early.
        unsafe {
            (*context
                .cached_leaf_entries
                .add(cached_entry_mask.trailing_zeros() as usize))
            .set(joblet);
        };

        let leaf_index = context.cached_leaf_index;

        // Through the cached pointer or through the index, see `TreeSettings::FREE_ENTRY_CACHE_BY_POINTER`.
        let leaf = if S::FREE_ENTRY_CACHE_BY_POINTER {
            // SAFETY: a cache with entries has a leaf, of this tree.
            unsafe { &*context.cached_leaf }
        } else {
            self.leaf(leaf_index)
        };

        joblet_assert!(
            core::ptr::eq(leaf, self.leaf(leaf_index)),
            "the cached leaf and its index differ"
        );

        self.publish_work_masks_for_add(leaf, leaf_index, joblet_bit, priority)
    }

    per_instruction_set! {
        /// The cold path of an add, for an empty add cache: takes over the release cache, or refills the add cache, or
        /// goes on with a full subtree.
        ///
        /// It gets the subtree from the context and not as one more argument: the four that it has fit in the registers
        /// of Win64, so that an add jumps here without a stack frame.
        fn add_with_empty_cache(context: &mut ThreadContext<'_, N, S>, joblet: *mut Joblet, priority: u32) -> AddResult<S> = add_with_empty_cache_body;
    }

    #[inline(always)]
    fn add_with_empty_cache_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        joblet: *mut Joblet,
        priority: u32,
    ) -> AddResult<S> {
        let subtree_index = Self::subtree_index_of_context(context);

        // Spend an entry that this thread owns already before the look at the spill lists: it takes nothing from the
        // tree that a spilled joblet could wait for.
        let mut entry_index = if S::FREE_ENTRY_RELEASE_CACHE {
            self.try_take_release_cache_entry(context, subtree_index)
        } else {
            None
        };

        if entry_index.is_none() {
            entry_index = if unlikely(self.has_spilled_work()) {
                // Take one entry only, and do not refill the cache, while spilled joblets wait for theirs.
                self.try_allocate_entry(subtree_index, context.allocation_hint)
            } else {
                self.try_refill_free_entry_cache(context, subtree_index)
            };
        }

        let Some(entry_index) = entry_index else {
            core::hint::cold_path();
            return self.add_to_full_tree(context.allocation_hint, joblet, priority, subtree_index);
        };

        self.publish_entry_for_add(entry_index, joblet, priority)
    }

    /// Dispatches an add when our subtree is full: borrows an entry if another subtree may have one, or else evicts or
    /// spills. The borrow has its own function, so that an eviction does not save registers for it.
    #[inline(never)]
    fn add_to_full_tree(
        &self,
        allocation_hint: u32,
        joblet: *mut Joblet,
        priority: u32,
        subtree_index: u32,
    ) -> AddResult<S> {
        // A relaxed hint: the scan of the borrow loads the free masks of the lenders with acquire.
        if self.has_free_subtree_other_than(subtree_index) {
            return self.add_to_full_subtree(allocation_hint, joblet, priority, subtree_index);
        }

        // The tree is full.
        self.evict_or_spill_joblet(joblet, priority, subtree_index)
    }

    /// Borrows a free entry of another subtree, and evicts or spills when there is none left.
    #[inline(never)]
    fn add_to_full_subtree(
        &self,
        allocation_hint: u32,
        joblet: *mut Joblet,
        priority: u32,
        subtree_index: u32,
    ) -> AddResult<S> {
        let entry_index = self.try_borrow_free_entry(subtree_index, allocation_hint);

        if unlikely(entry_index == INVALID_INDEX) {
            return self.evict_or_spill_joblet(joblet, priority, subtree_index);
        }

        self.publish_entry_for_add(entry_index, joblet, priority)
    }

    /// Adds several joblets at one priority, for less than one [`add`](Self::add) each.
    ///
    /// Returns an empty idle mask for an empty batch.
    ///
    /// # Panics
    /// If the context is bound to another tree.
    ///
    /// # Safety
    /// See [`add`](Self::add): the same goes for every joblet of the batch, and no joblet may be in it twice.
    #[inline]
    pub unsafe fn add_batch(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        mut joblets: &[S::Handle],
        priority: u32,
    ) -> AddResult<S> {
        if !self.is_bound(context) {
            return invalid_context_trap_for_add(self);
        }

        joblet_assert!((priority as usize) < N, "priority out of range");

        if unlikely(joblets.is_empty()) {
            return Self::empty_add_result();
        }

        // Reject joblets that are in the batch twice, or in a tree already.
        if crate::HAS_ASSERT_CHECKS {
            for joblet in joblets {
                Self::assert_not_added(joblet.into_raw());
            }
        }

        let subtree_index = Self::subtree_index_of_context(context);

        // Spend the cached entries first: a batch must not borrow, evict or spill while it holds some. It never
        // refills the cache.
        let cached_entry_mask = context.cached_entry_mask;

        if cached_entry_mask != 0 {
            let leaf_entries = context.cached_leaf_entries;
            let mut remaining_mask = cached_entry_mask;
            let mut num_taken = 0;

            // Store the joblets into the cached entries, and clear the bits of these in one pass.
            loop {
                // SAFETY: the context owns this entry, `cached_leaf_entries` is the first one of its leaf, and
                // `num_taken` is below the number of joblets.
                unsafe {
                    let joblet = joblets.get_unchecked(num_taken).into_raw();
                    (*leaf_entries.add(remaining_mask.trailing_zeros() as usize)).set(joblet);
                }

                remaining_mask &= remaining_mask - 1;
                num_taken += 1;

                if remaining_mask == 0 || num_taken == joblets.len() {
                    break;
                }
            }

            context.cached_entry_mask = remaining_mask;

            let leaf_index = context.cached_leaf_index;
            let leaf = if S::FREE_ENTRY_CACHE_BY_POINTER {
                // SAFETY: a cache with entries has a leaf, of this tree.
                unsafe { &*context.cached_leaf }
            } else {
                self.leaf(leaf_index)
            };

            let taken_mask = cached_entry_mask ^ remaining_mask;

            if unlikely(super::fetch_set_owned_bits(leaf.pending_work(priority), taken_mask) == 0) {
                self.publish_work_masks_above_leaf_in_place(leaf_index, priority);
            }

            // SAFETY: the loop stops at the end of the slice.
            joblets = unsafe { joblets.get_unchecked(num_taken..) };

            if likely(joblets.is_empty()) {
                return self.finish_add();
            }
        }

        // Probe the leaf of the hint directly, so that a batch that fits in it costs two read-modify-writes: one that
        // reserves and one that publishes.
        let leaf_lane = Self::BIAS.leaf_lane(context.allocation_hint);
        let joblet_lane_mask = lane_and_above_mask(Self::BIAS.joblet_lane(context.allocation_hint));
        let leaf_index = subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE + leaf_lane;

        // A leaf takes 64 joblets at most, so the count may saturate.
        let reserved_mask = Self::try_reserve_free_entries(
            self.leaf(leaf_index),
            joblet_lane_mask,
            u32::try_from(joblets.len()).unwrap_or(u32::MAX),
        );

        if likely(reserved_mask != 0) {
            self.publish_entries(leaf_index, reserved_mask, joblets, priority);

            // SAFETY: at most as many entries as joblets were reserved.
            joblets = unsafe { joblets.get_unchecked(reserved_mask.count_ones() as usize..) };

            if likely(joblets.is_empty()) {
                return self.finish_add();
            }
        }

        self.add_batch_to_full_leaf(context, joblets, priority)
    }

    /// Returns the result of an empty batch: an idle mask of 0 when the settings ask for one.
    #[inline(always)]
    fn empty_add_result() -> AddResult<S> {
        super::idle::add_result::<S::IdleWake>(|| 0)
    }

    /// The cold path of a batch, when the leaf of the hint cannot hold all of it. It never touches the entry caches of
    /// the context.
    ///
    /// Out of line, so that the path of a batch that fits in one leaf stays free of the loops over leaves.
    #[inline(never)]
    fn add_batch_to_full_leaf(
        &self,
        context: &ThreadContext<'_, N, S>,
        mut joblets: &[S::Handle],
        priority: u32,
    ) -> AddResult<S> {
        let subtree_index = Self::subtree_index_of_context(context);
        let allocation_hint = context.allocation_hint;
        let leaf_lane = Self::BIAS.leaf_lane(allocation_hint);
        let joblet_lane_mask = lane_and_above_mask(Self::BIAS.joblet_lane(allocation_hint));

        // The leaf of the hint is full: clear its bit, and skip it in the scan below.
        let mut tried_leaves = 1 << leaf_lane;

        self.clear_free_leaf_mask(
            subtree_index,
            self.leaf(subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE + leaf_lane),
            tried_leaves,
        );

        // Publish the rest one leaf at a time, for as long as our subtree has free entries.
        while !joblets.is_empty() {
            let (leaf_index, reserved_mask) = self.try_reserve_free_entries_by_scan(
                subtree_index,
                leaf_lane,
                joblet_lane_mask,
                u32::try_from(joblets.len()).unwrap_or(u32::MAX),
                &mut tried_leaves,
            );

            if reserved_mask == 0 {
                break;
            }

            self.publish_entries(leaf_index, reserved_mask, joblets, priority);
            joblets = joblets
                .get(reserved_mask.count_ones() as usize..)
                .unwrap_or_default();
        }

        // Borrow, evict or spill for what is left. The idle mask of the last add covers them all.
        let Some((last_joblet, joblets)) = joblets.split_last() else {
            return self.finish_add();
        };

        for joblet in joblets {
            let _: AddResult<S> =
                self.add_to_full_tree(allocation_hint, joblet.into_raw(), priority, subtree_index);
        }

        self.add_to_full_tree(
            allocation_hint,
            last_joblet.into_raw(),
            priority,
            subtree_index,
        )
    }
}
