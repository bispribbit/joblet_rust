// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The idle mask, see [`IdleWake`].
//!
//! See `idle_subtree_mask.md` and `miss_and_parking_guarantee.md` in `docs/details` of the C++ library.

use super::{Tree, work_masks::AddResult};
use crate::settings::{IdleMask, IdleWake, IdleWakeMode, RootStorage, TreeSettings};
use crate::sync::{
    AcqRel, Acquire, AtomicU64, Relaxed, SeqCst, fence, full_barrier_after_rmw, unlikely,
};
use crate::thread_context::ThreadContext;

/// Lets the sealed method of the mode be called by its short name.
#[inline(always)]
pub(super) fn add_result<M: IdleWakeMode>(load_idle_mask: impl FnOnce() -> u64) -> M::AddResult {
    M::add_result(load_idle_mask)
}

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    /// Returns the mask of the subtrees, or of the domains, with an idle worker.
    #[inline(always)]
    fn idle_children(&self) -> &AtomicU64 {
        self.root.idle_children()
    }

    /// Ends an add on a locked publish: reads the idle mask after it, so that no idle worker misses the new work.
    #[inline(always)]
    pub(super) fn finish_add(&self) -> AddResult<S> {
        add_result::<S::IdleWake>(|| {
            // The locked publish is a full barrier already on x86-64, so this only holds the compiler back there.
            // Elsewhere it is a `SeqCst` fence before the relaxed load.
            full_barrier_after_rmw();
            self.idle_children().load(Relaxed)
        })
    }

    /// Ends an add on a spill, whose last write can be a plain release store, so that it needs a real fence on every
    /// architecture.
    #[inline(always)]
    pub(super) fn finish_spilled_add(&self) -> AddResult<S> {
        add_result::<S::IdleWake>(|| {
            fence(SeqCst);
            self.idle_children().load(Relaxed)
        })
    }
}

impl<const N: usize, S: TreeSettings<IdleWake = IdleWake>> Tree<N, S> {
    /// Marks the subtree of the context, and its domain, as idle, with a full barrier.
    ///
    /// Then try one last [`try_remove`](Self::try_remove), or [`try_remove_final`](Self::try_remove_final) with masks,
    /// and sleep only if it misses and [`contains`](Self::contains) or [`contains_below`](Self::contains_below) finds
    /// no work.
    pub fn announce_idle(&self, context: &ThreadContext<'_, N, S>) {
        self.assert_bound(context);

        // With several domains, set the bit in the domain first, and then the one in the root whatever it was.
        if Self::IS_MULTI_DOMAIN {
            let domain_index = self.domain_of(context.subtree_index);

            self.domain(domain_index)
                .idle()
                .fetch_or(1 << self.local_of(context.subtree_index), SeqCst);
            self.idle_children().fetch_or(1 << domain_index, SeqCst);
        } else {
            self.idle_children()
                .fetch_or(1 << context.subtree_index, SeqCst);
        }

        // The loads of the last removal before the sleep must not move ahead of the announcement. This is a fence
        // except on x86-64, where the locked operation is one.
        full_barrier_after_rmw();
    }

    /// Clears the idle bit of a worker that took work after [`announce_idle`](Self::announce_idle), or that woke up.
    ///
    /// Returns false if an add claimed the bit already, so that a wake is on its way.
    pub fn cancel_idle(&self, context: &ThreadContext<'_, N, S>) -> bool {
        self.assert_bound(context);

        // With several domains, the next claim clears the bit of an empty domain.
        let (mask, bit) = if Self::IS_MULTI_DOMAIN {
            let domain = self.domain(self.domain_of(context.subtree_index));
            (domain.idle(), 1 << self.local_of(context.subtree_index))
        } else {
            (self.idle_children(), 1 << context.subtree_index)
        };

        mask.fetch_and(!bit, AcqRel) & bit != 0
    }

    /// Claims one idle subtree of `idle_mask` and returns its index: wake one sleeper of that subtree.
    ///
    /// Tries the subtrees of `preferred_mask` first, and never one outside `eligible_mask`. Both hold one bit per
    /// subtree, or per domain in a tree of several domains. Returns `None` when other threads claimed them all.
    pub fn claim_idle_worker(
        &self,
        idle_mask: IdleMask,
        preferred_mask: u64,
        eligible_mask: u64,
    ) -> Option<u32> {
        let mut remaining_mask = idle_mask.0 & eligible_mask;

        while remaining_mask != 0 {
            let preferred = remaining_mask & preferred_mask;
            let candidates = if preferred != 0 {
                preferred
            } else {
                remaining_mask
            };
            let bit = candidates.isolate_lowest_one();

            if Self::IS_MULTI_DOMAIN {
                remaining_mask &= !bit;

                if let Some(subtree_index) = self.claim_idle_worker_in_domain(bit.trailing_zeros())
                {
                    return Some(subtree_index);
                }
            } else {
                let old_idle_mask = self.idle_children().fetch_and(!bit, AcqRel);

                if old_idle_mask & bit != 0 {
                    return Some(bit.trailing_zeros());
                }

                // Try again with the mask that the operation returned, so that eligible workers that just went idle
                // count too.
                remaining_mask = old_idle_mask & eligible_mask;
            }
        }

        None
    }

    /// Claims the lowest idle subtree of a domain. Clears the bit of the domain in the root when it has none.
    fn claim_idle_worker_in_domain(&self, domain_index: u32) -> Option<u32> {
        if unlikely(domain_index >= self.nodes.num_domains) {
            return None;
        }

        let domain_bit = 1 << domain_index;
        let domain_idle_mask = self.domain(domain_index).idle();
        let mut local_mask = domain_idle_mask.load(Acquire);

        loop {
            while local_mask != 0 {
                let local_bit = local_mask.isolate_lowest_one();
                let old_local_mask = domain_idle_mask.fetch_and(!local_bit, AcqRel);

                if old_local_mask & local_bit != 0 {
                    return Some(self.first_subtree_of(domain_index) + local_bit.trailing_zeros());
                }

                local_mask = old_local_mask;
            }

            // Clear the bit of the empty domain. Restore it and claim when a worker went idle in the meantime.
            self.idle_children().fetch_and(!domain_bit, AcqRel);

            local_mask = domain_idle_mask.load(Acquire);
            if local_mask == 0 {
                return None;
            }

            self.idle_children().fetch_or(domain_bit, AcqRel);
        }
    }

    /// Returns the idle mask after a full fence, for work that was not published by an add: call it after
    /// [`boost_n`](Self::boost_n) raised joblets.
    pub fn idle_mask(&self) -> IdleMask {
        // A real fence, because a boost can end on a release store and not on a locked operation.
        fence(SeqCst);

        IdleMask(self.idle_children().load(Relaxed))
    }
}
