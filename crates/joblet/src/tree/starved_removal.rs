// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Removals that serve a lower priority now and then, see [`TreeSettings::STARVED_REMOVAL_PERIOD`].

#![expect(
    clippy::indexing_slicing,
    reason = "the indices are priorities below N, and this is not a hot path"
)]

use core::{mem, ptr};

use super::{INVALID_INDEX, Tree};
use crate::bits::lane_and_above_mask;
use crate::joblet::Joblet;
use crate::settings::TreeSettings;
use crate::sync::{Acquire, Relaxed, unlikely};
use crate::thread_context::{ThreadContext, countdown_from};

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    #[inline(never)]
    pub(super) fn try_remove_starved(&self, context: &mut ThreadContext<'_, N, S>) -> *mut Joblet {
        let priority = self.choose_starved_priority(
            context,
            Self::ALL_PRIORITIES_MASK,
            Self::ALL_SUBTREES_MASK,
        );

        if let Some(priority) = priority {
            let joblet =
                self.serve_starved_priority(context, priority, Self::ALL_SUBTREES_MASK, false);

            if !joblet.is_null() {
                return joblet;
            }
        }

        self.try_remove_from_subtree(context, Self::subtree_index_of_context(context))
    }

    /// The same for a masked removal, within its masks.
    #[inline(never)]
    pub(super) fn try_remove_starved_masked(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority_mask: u32,
        steal_mask: u64,
    ) -> *mut Joblet {
        let subtree_index = Self::subtree_index_of_context(context);

        // Our own subtree always counts. With several domains, only its domain has a bit in the root.
        let (subtree_mask, choice_mask) = if Self::IS_MULTI_DOMAIN {
            (
                steal_mask,
                steal_mask | (1 << self.domain_of(subtree_index)),
            )
        } else {
            (
                steal_mask | (1 << subtree_index),
                steal_mask | (1 << subtree_index),
            )
        };

        if let Some(priority) = self.choose_starved_priority(context, priority_mask, choice_mask) {
            let joblet = self.serve_starved_priority(context, priority, subtree_mask, true);

            if !joblet.is_null() {
                return joblet;
            }
        }

        self.try_remove_masked_raw(context, priority_mask, steal_mask)
    }

    /// Restarts the countdown, and picks the priority whose turn it is among those that wait behind another one.
    ///
    /// Returns `None` when this has to be an ordinary removal: no priority waits, or priority 0 has work.
    #[inline(always)]
    fn choose_starved_priority(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority_mask: u32,
        subtree_mask: u64,
    ) -> Option<u32> {
        let state = &mut context.starved_removal;

        state.countdown = countdown_from(state.period);

        if unlikely(state.period == 0) {
            return None;
        }

        // Relaxed: these are hints, and the removal looks again.
        let mut pending_priorities = 0;

        unroll_priorities!(N, 0, |PRIORITY| {
            let has_work = if Self::IS_SINGLE_SUBTREE {
                self.subtree(0).pending_work(PRIORITY).load(Relaxed)
                    | self.spilled_children(PRIORITY)
            } else {
                (self.root().pending_work(PRIORITY).load(Relaxed) | self.spilled_children(PRIORITY))
                    & subtree_mask
            };

            pending_priorities |= u32::from(has_work != 0) << PRIORITY;
        });

        pending_priorities &= priority_mask;

        if pending_priorities & 1 != 0 || pending_priorities == 0 {
            return None;
        }

        let most_important_bit = pending_priorities.isolate_lowest_one();
        let waiting_priorities = pending_priorities ^ most_important_bit;

        if waiting_priorities == 0 {
            return None;
        }

        let waiting_from_next = waiting_priorities & !((1 << state.next_priority) - 1);
        let served_priority = (if waiting_from_next != 0 {
            waiting_from_next
        } else {
            waiting_priorities
        })
        .trailing_zeros();

        state.next_priority = served_priority + 1;

        Some(served_priority)
    }

    /// Takes a joblet of a priority from the spill lists and from the resident entries, which go first in turn.
    #[inline(always)]
    fn serve_starved_priority(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority: u32,
        subtree_mask: u64,
        is_one_priority: bool,
    ) -> *mut Joblet {
        let priority_bit = 1 << priority;
        let is_spilled_first = context.starved_removal.spilled_first_mask & priority_bit != 0;

        context.starved_removal.spilled_first_mask ^= priority_bit;

        if is_spilled_first {
            let joblet = self.try_remove_starved_spilled(context, priority, subtree_mask);
            if !joblet.is_null() {
                return joblet;
            }
        }

        let joblet =
            self.try_remove_starved_resident(context, priority, subtree_mask, is_one_priority);

        if !joblet.is_null() || is_spilled_first {
            return joblet;
        }

        self.try_remove_starved_spilled(context, priority, subtree_mask)
    }

    #[inline]
    fn try_remove_starved_spilled(
        &self,
        context: &ThreadContext<'_, N, S>,
        priority: u32,
        subtree_mask: u64,
    ) -> *mut Joblet {
        let subtree_index = Self::subtree_index_of_context(context);

        if !Self::IS_SINGLE_SUBTREE {
            let test_mask = if Self::IS_MULTI_DOMAIN {
                subtree_mask | (1 << self.domain_of(subtree_index))
            } else {
                subtree_mask
            };

            if self.spilled_children(priority) & test_mask == 0 {
                return ptr::null_mut();
            }
        }

        self.try_remove_spilled_joblet_at_priority(subtree_index, priority, subtree_mask)
    }

    /// Scans the resident entries of a priority, and of the ones below unless `is_one_priority`, with the bias of
    /// that priority in place of the ordinary one.
    #[inline]
    fn try_remove_starved_resident(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority: u32,
        subtree_mask: u64,
        is_one_priority: bool,
    ) -> *mut Joblet {
        let root_mask = if Self::IS_SINGLE_SUBTREE {
            self.subtree(0).pending_work(priority).load(Acquire)
        } else if Self::IS_MULTI_DOMAIN {
            self.root().pending_work(priority).load(Acquire)
                & (subtree_mask | (1 << self.domain_of(context.subtree_index)))
        } else {
            self.root().pending_work(priority).load(Acquire) & subtree_mask
        };

        if root_mask == 0 {
            return ptr::null_mut();
        }

        Self::swap_starved_bias(context, priority);

        let joblet = if Self::IS_SINGLE_SUBTREE {
            if is_one_priority {
                self.drain_subtree(context, self.subtree(0), 0, priority, root_mask)
            } else {
                self.try_remove_from_priorities(context, priority)
            }
        } else if Self::IS_MULTI_DOMAIN {
            self.try_remove_starved_from_domains(
                context,
                priority,
                root_mask,
                subtree_mask,
                is_one_priority,
            )
        } else if is_one_priority {
            let subtree_lane_mask =
                lane_and_above_mask(Self::BIAS.subtree_lane(context.descent_bias));

            self.try_remove_from_root_at_priority(context, priority, root_mask, subtree_lane_mask)
        } else {
            self.try_remove_from_root(context, priority, root_mask)
        };

        Self::swap_starved_bias(context, priority);
        joblet
    }

    /// Swaps the bias of the context with the one of a starved priority.
    #[inline(always)]
    const fn swap_starved_bias(context: &mut ThreadContext<'_, N, S>, priority: u32) {
        let state = &mut context.starved_removal;

        mem::swap(
            &mut context.descent_bias,
            &mut state.descent_bias[priority as usize],
        );
        mem::swap(
            &mut context.descent_residency,
            &mut state.descent_residency[priority as usize],
        );
    }

    #[inline]
    fn try_remove_starved_from_domains(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority: u32,
        mut root_mask: u64,
        subtree_mask: u64,
        is_one_priority: bool,
    ) -> *mut Joblet {
        let own_subtree_index = context.subtree_index;
        let own_domain_bit = 1 << self.domain_of(own_subtree_index);

        // A steal mask without our own domain still allows our own subtree: drain it by itself.
        if subtree_mask & own_domain_bit == 0 {
            let subtree = self.subtree(own_subtree_index);
            let own_subtree_mask = subtree.pending_work(priority).load(Acquire);

            if own_subtree_mask != 0 {
                let joblet = self.drain_subtree(
                    context,
                    subtree,
                    own_subtree_index,
                    priority,
                    own_subtree_mask,
                );

                if !joblet.is_null() {
                    return joblet;
                }
            }

            root_mask &= !own_domain_bit;
        }

        if root_mask == 0 {
            return ptr::null_mut();
        }

        if is_one_priority {
            let lanes = self.decode_bias_lanes(context.descent_bias);

            self.try_remove_from_domains_at_priority(
                context,
                priority,
                root_mask,
                lanes,
                INVALID_INDEX,
            )
        } else {
            self.try_remove_from_domains(context, priority, root_mask, INVALID_INDEX)
        }
    }
}
