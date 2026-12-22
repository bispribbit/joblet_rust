// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Removals that are limited to some priorities, and to steals from some subtrees.
//!
//! See `masked_removal.md` and `miss_and_parking_guarantee.md` in `docs/details` of the C++ library.

use core::ptr;

use super::Tree;
use super::add::invalid_context_trap;
use crate::bits::lane_and_above_mask;
use crate::joblet::{Handle, Joblet};
use crate::node::Subtree;
use crate::settings::TreeSettings;
use crate::sync::{Acquire, unlikely};
use crate::thread_context::ThreadContext;

/// Where the priority to resume at starts in the packed argument of the slow walk, above the priority mask.
const RESUME_PRIORITY_SHIFT: u32 = 16;

/// What the search for the next priority of the walk found: `N` when there is none left.
struct NextPriority {
    priority: u32,
    subtree_mask: u64,
    other_subtrees: u64,
}

/// The masks of a walk that do not change on the way.
#[derive(Clone, Copy)]
struct WalkMasks {
    /// The bit of our own subtree in the root. Unused with several domains.
    own_bit: u64,
    /// The children of the root that the steal mask allows.
    stealable: u64,
    /// The children of the root that it does not allow.
    outside: u64,
}

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    /// Tries to remove one joblet of the priorities in `priority_mask`, where bit P is priority P.
    ///
    /// Looks in the home subtree of the context whatever `steal_mask` is, and steals from the subtrees in
    /// `steal_mask`: one bit per subtree, or per domain in a tree of several domains.
    ///
    /// The order among the priorities of the mask stays strict, and wins over the steal mask: work outside the steal
    /// mask is taken after all rather than less important work inside it. When there is only work outside the steal
    /// mask, the call misses. A steal mask of 0 drains the home subtree.
    ///
    /// Every priority that is added must be in the mask of some worker. A call may miss once on a trace of work that is
    /// gone: see [`try_remove_final`](Self::try_remove_final) before a worker parks. Use a context of its own for a
    /// priority that is only polled now and then, because all priorities share the bias of a context.
    ///
    /// The call counts towards [`STARVED_REMOVAL_PERIOD`](TreeSettings::STARVED_REMOVAL_PERIOD), and then serves a
    /// priority of the mask. Work at priority 0 only prevents that when the mask has priority 0.
    ///
    /// # Panics
    /// If the context is bound to another tree.
    #[inline]
    pub fn try_remove_masked(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority_mask: u32,
        steal_mask: u64,
    ) -> Option<S::Handle> {
        if !self.is_bound(context) {
            return S::Handle::from_raw(invalid_context_trap());
        }

        // Serve a starved priority now and then, within both masks.
        if S::STARVED_REMOVAL_PERIOD != 0 {
            context.starved_removal.countdown -= 1;

            if unlikely(context.starved_removal.countdown == 0) {
                let priority_mask = priority_mask & Self::ALL_PRIORITIES_MASK;

                return S::Handle::from_raw(self.try_remove_starved_masked(
                    context,
                    priority_mask,
                    steal_mask,
                ));
            }
        }

        S::Handle::from_raw(self.try_remove_masked_raw(context, priority_mask, steal_mask))
    }

    /// The last masked removal before a worker parks: tries once per priority and once more, so that the last try gets
    /// past every trace of work that is gone.
    ///
    /// Call it after [`announce_idle`](Self::announce_idle), or after the fence of an event count.
    ///
    /// # Panics
    /// If the context is bound to another tree.
    #[inline]
    pub fn try_remove_final(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority_mask: u32,
        steal_mask: u64,
    ) -> Option<S::Handle> {
        let max_attempts = (priority_mask & Self::ALL_PRIORITIES_MASK).count_ones() + 1;

        (0..max_attempts).find_map(|_| self.try_remove_masked(context, priority_mask, steal_mask))
    }

    /// Packs the priority mask (low half) and the priority to resume at (high half) into one word, so that the
    /// arguments of the slow walk fit in the registers of Win64.
    #[inline(always)]
    const fn pack_resume_priority(priority_mask: u32, priority: u32) -> u32 {
        (priority_mask & Self::ALL_PRIORITIES_MASK) | (priority << RESUME_PRIORITY_SHIFT)
    }

    /// Walks the priorities of the mask, and jumps to a cold path as soon as one has work.
    ///
    /// Unrolled, so that every priority has constant offsets and jumps of its own.
    #[inline(always)]
    pub(super) fn try_remove_masked_raw(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority_mask: u32,
        steal_mask: u64,
    ) -> *mut Joblet {
        let subtree_index = Self::subtree_index_of_context(context);
        let subtree = self.subtree(subtree_index);

        unroll_priorities!(N, 0, |PRIORITY| {
            if priority_mask & (1 << PRIORITY) != 0 {
                // Our own subtree first, whatever the steal mask is.
                let subtree_mask = subtree.pending_work(PRIORITY).load(Acquire);

                if unlikely(subtree_mask != 0) {
                    return self.drain_subtree(
                        context,
                        subtree,
                        subtree_index,
                        PRIORITY,
                        subtree_mask,
                    );
                }

                if !Self::IS_SINGLE_SUBTREE {
                    // Test the whole root mask before the steal mask, so that a miss pays for one check only.
                    let root_mask = self.root().pending_work(PRIORITY).load(Acquire);

                    if unlikely(root_mask != 0) {
                        // Our own bit counts too, so that the walk clears it if it is stale, and looks at the other
                        // subtrees of our own domain.
                        let own_bit = if Self::IS_MULTI_DOMAIN {
                            1 << self.domain_of(subtree_index)
                        } else {
                            1 << subtree_index
                        };
                        let steal_mask_and_own = steal_mask | own_bit;
                        let packed_mask = Self::pack_resume_priority(priority_mask, PRIORITY);

                        // The walk of a tree of one domain takes the mask with our own bit.
                        let steal_mask = if Self::IS_MULTI_DOMAIN {
                            steal_mask
                        } else {
                            steal_mask_and_own
                        };

                        return if root_mask & steal_mask_and_own != 0 {
                            self.try_remove_masked_slow(context, packed_mask, steal_mask)
                        } else {
                            // There is only work outside the steal mask at this priority.
                            self.try_remove_masked_held(context, packed_mask, steal_mask)
                        };
                    }
                }
            }
        });

        // No resident work: go on with the spill lists if they may hold any.
        if unlikely(self.has_spilled_work()) {
            return if Self::IS_SINGLE_SUBTREE {
                self.try_remove_masked_spilled(priority_mask & Self::ALL_PRIORITIES_MASK)
            } else {
                self.try_remove_masked_slow(
                    context,
                    Self::pack_resume_priority(priority_mask, N as u32),
                    steal_mask,
                )
            };
        }

        ptr::null_mut()
    }

    /// Loads the root mask for a caller that saw our subtree empty, and clears our stale bits.
    ///
    /// With several domains, the bit of our own domain only stays when another subtree of it holds work.
    #[inline(always)]
    fn load_other_children(
        &self,
        priority: u32,
        subtree_index: u32,
        subtree: &Subtree<N>,
        own_bit: u64,
    ) -> u64 {
        let root_mask = self.root().pending_work(priority).load(Acquire);

        if !Self::IS_MULTI_DOMAIN {
            if unlikely(root_mask & own_bit != 0) {
                self.clear_set_root_work_mask(priority, subtree_index, subtree);
            }

            return root_mask;
        }

        let own_domain_index = self.domain_of(subtree_index);
        let own_domain_bit = 1 << own_domain_index;

        if root_mask & own_domain_bit == 0 {
            return root_mask;
        }

        let domain_mask = self
            .domain(own_domain_index)
            .pending_work(priority)
            .load(Acquire);

        if unlikely(domain_mask == 0) {
            self.clear_top_work_mask(priority, own_domain_index);
            return root_mask & !own_domain_bit;
        }

        let own_local_bit = 1 << self.local_of(subtree_index);

        if unlikely(domain_mask & own_local_bit != 0) {
            self.clear_domain_work_bit(priority, subtree_index, subtree);
        }

        if domain_mask & !own_local_bit != 0 {
            root_mask
        } else {
            root_mask & !own_domain_bit
        }
    }

    /// Finds the next priority with work that the walk may take, and notes the first one with work outside the steal
    /// mask only in `outside_priority`.
    #[inline(always)]
    fn find_next_masked_priority(
        &self,
        subtree: &Subtree<N>,
        subtree_index: u32,
        remaining_priority_mask: u32,
        masks: WalkMasks,
        outside_priority: &mut u32,
    ) -> NextPriority {
        // The walk has always looked at priority 0 already, or it is not in the mask.
        unroll_priorities!(N, 1, |PRIORITY| {
            if remaining_priority_mask & (1 << PRIORITY) != 0 {
                let subtree_mask = subtree.pending_work(PRIORITY).load(Acquire);

                if unlikely(subtree_mask != 0) {
                    return NextPriority {
                        priority: PRIORITY,
                        subtree_mask,
                        other_subtrees: 0,
                    };
                }

                let root_mask =
                    self.load_other_children(PRIORITY, subtree_index, subtree, masks.own_bit);

                if unlikely(root_mask != 0) {
                    let other_subtrees = root_mask & masks.stealable;

                    if unlikely(other_subtrees != 0) {
                        return NextPriority {
                            priority: PRIORITY,
                            subtree_mask: 0,
                            other_subtrees,
                        };
                    }

                    // Note the most important priority with work outside the steal mask only.
                    if *outside_priority == N as u32 && root_mask & masks.outside != 0 {
                        *outside_priority = PRIORITY;
                    }
                }
            }
        });

        NextPriority {
            priority: N as u32,
            subtree_mask: 0,
            other_subtrees: 0,
        }
    }

    /// Scans the children of the root in `root_mask` at one priority, from the bias of the context.
    #[inline(always)]
    fn try_remove_from_children(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority: u32,
        root_mask: u64,
        subtree_index: u32,
    ) -> *mut Joblet {
        if Self::IS_MULTI_DOMAIN {
            let lanes = self.decode_bias_lanes(context.descent_bias);

            self.try_remove_from_domains_at_priority(
                context,
                priority,
                root_mask,
                lanes,
                subtree_index,
            )
        } else {
            let subtree_lane_mask =
                lane_and_above_mask(Self::BIAS.subtree_lane(context.descent_bias));

            self.try_remove_from_root_at_priority(context, priority, root_mask, subtree_lane_mask)
        }
    }

    per_instruction_set! {
        /// Goes on with the walk at the priority in the high half of `packed_priority_mask`. `N` stands for the spill
        /// lists.
        fn try_remove_masked_slow(context: &mut ThreadContext<'_, N, S>, packed_priority_mask: u32, steal_mask: u64) -> *mut Joblet = try_remove_masked_slow_body;
    }

    #[inline(always)]
    fn try_remove_masked_slow_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        packed_priority_mask: u32,
        steal_mask: u64,
    ) -> *mut Joblet {
        let priority_mask = packed_priority_mask & Self::ALL_PRIORITIES_MASK;
        let subtree_index = context.subtree_index;
        let subtree = self.subtree(subtree_index);

        let masks = if Self::IS_MULTI_DOMAIN {
            WalkMasks {
                own_bit: 0,
                stealable: steal_mask,
                outside: !steal_mask,
            }
        } else {
            let own_bit = 1 << subtree_index;

            WalkMasks {
                own_bit,
                stealable: steal_mask & !own_bit,
                outside: !(steal_mask | own_bit),
            }
        };

        // The most important priority with work outside the steal mask only.
        let mut outside_priority = N as u32;
        let mut remaining_priority_mask = 0;

        let mut next = NextPriority {
            priority: packed_priority_mask >> RESUME_PRIORITY_SHIFT,
            subtree_mask: 0,
            other_subtrees: 0,
        };

        // Load the masks of the first priority again: they may have changed.
        if next.priority < N as u32 {
            remaining_priority_mask = priority_mask & !((2 << next.priority) - 1);
            next.subtree_mask = subtree.pending_work(next.priority).load(Acquire);

            if next.subtree_mask == 0 {
                let root_mask =
                    self.load_other_children(next.priority, subtree_index, subtree, masks.own_bit);

                next.other_subtrees = root_mask & masks.stealable;

                if next.other_subtrees == 0 && root_mask & masks.outside != 0 {
                    outside_priority = next.priority;
                }
            }
        }

        while next.priority < N as u32 {
            let priority = next.priority;

            // More important work outside the steal mask goes before less important work inside.
            if unlikely(outside_priority < priority) {
                let joblet = self.try_remove_masked_outside(context, outside_priority);
                if !joblet.is_null() {
                    return joblet;
                }

                outside_priority = N as u32;
            }

            if next.subtree_mask != 0 {
                let joblet = self.drain_subtree(
                    context,
                    subtree,
                    subtree_index,
                    priority,
                    next.subtree_mask,
                );
                if !joblet.is_null() {
                    return joblet;
                }

                // Our own bit is not looked at again here, only the others.
                next.other_subtrees = masks.stealable
                    & if Self::IS_MULTI_DOMAIN {
                        self.load_other_children(priority, subtree_index, subtree, 0)
                    } else {
                        self.root().pending_work(priority).load(Acquire)
                    };
            }

            if next.other_subtrees != 0 {
                let joblet = self.try_remove_from_children(
                    context,
                    priority,
                    next.other_subtrees,
                    subtree_index,
                );
                if !joblet.is_null() {
                    return joblet;
                }
            }

            next = self.find_next_masked_priority(
                subtree,
                subtree_index,
                remaining_priority_mask,
                masks,
                &mut outside_priority,
            );
            remaining_priority_mask &= !((2 << next.priority) - 1);
        }

        // Then the spill lists of the priorities in the mask, in our own subtree and in what the steal mask allows.
        if unlikely(self.has_spilled_work()) {
            // Our own subtree counts whatever the steal mask is.
            let spill_steal_mask = steal_mask | masks.own_bit;
            let spill_test_mask = if Self::IS_MULTI_DOMAIN {
                steal_mask | (1 << self.domain_of(subtree_index))
            } else {
                spill_steal_mask
            };

            let mut spill_priorities = priority_mask;

            while spill_priorities != 0 {
                let priority = spill_priorities.trailing_zeros();
                spill_priorities &= spill_priorities - 1;

                if self.spilled_children(priority) & spill_test_mask == 0 {
                    continue;
                }

                // More important work outside the steal mask goes before less important spilled work too.
                if unlikely(outside_priority < priority) {
                    let joblet = self.try_remove_masked_outside(context, outside_priority);
                    if !joblet.is_null() {
                        return joblet;
                    }

                    outside_priority = N as u32;
                }

                let joblet = self.try_remove_spilled_joblet_at_priority(
                    subtree_index,
                    priority,
                    spill_steal_mask,
                );
                if !joblet.is_null() {
                    return joblet;
                }
            }
        }

        ptr::null_mut()
    }

    per_instruction_set! {
        /// Reached when the only work at the packed priority is outside the steal mask: jumps to the slow walk if a lower
        /// priority has work that the masks allow, and misses without a stack frame otherwise.
        fn try_remove_masked_held(context: &mut ThreadContext<'_, N, S>, packed_priority_mask: u32, steal_mask: u64) -> *mut Joblet = try_remove_masked_held_body;
    }

    #[inline(always)]
    fn try_remove_masked_held_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        packed_priority_mask: u32,
        steal_mask: u64,
    ) -> *mut Joblet {
        let subtree = self.subtree(context.subtree_index);

        let held_priority = packed_priority_mask >> RESUME_PRIORITY_SHIFT;
        let remaining_priority_mask =
            packed_priority_mask & Self::ALL_PRIORITIES_MASK & !((2 << held_priority) - 1);

        // Bit 0 is never set here, because the held priority is 0 or more.
        unroll_priorities!(N, 1, |PRIORITY| {
            if remaining_priority_mask & (1 << PRIORITY) != 0 {
                if unlikely(subtree.pending_work(PRIORITY).load(Acquire) != 0) {
                    return self.try_remove_masked_slow(context, packed_priority_mask, steal_mask);
                }

                if unlikely(self.root().pending_work(PRIORITY).load(Acquire) & steal_mask != 0) {
                    return self.try_remove_masked_slow(context, packed_priority_mask, steal_mask);
                }
            }
        });

        if unlikely(self.has_spilled_work()) {
            return self.try_remove_masked_slow(context, packed_priority_mask, steal_mask);
        }

        ptr::null_mut()
    }

    per_instruction_set! {
        /// Takes work of a priority from any other subtree, so that less important work does not go before it.
        fn try_remove_masked_outside(context: &mut ThreadContext<'_, N, S>, priority: u32) -> *mut Joblet = try_remove_masked_outside_body;
    }

    #[inline(always)]
    fn try_remove_masked_outside_body(
        &self,
        context: &mut ThreadContext<'_, N, S>,
        priority: u32,
    ) -> *mut Joblet {
        let subtree_index = context.subtree_index;

        let other_children = if Self::IS_MULTI_DOMAIN {
            self.load_other_children(priority, subtree_index, self.subtree(subtree_index), 0)
        } else {
            self.root().pending_work(priority).load(Acquire) & !(1 << subtree_index)
        };

        if other_children == 0 {
            return ptr::null_mut();
        }

        self.try_remove_from_children(context, priority, other_children, subtree_index)
    }

    /// The spill lists of a tree of one subtree. Out of line, so that the walk has no stack frame.
    #[inline(never)]
    fn try_remove_masked_spilled(&self, mut priority_mask: u32) -> *mut Joblet {
        while priority_mask != 0 {
            let joblet = self.try_remove_spilled_joblet_at_priority(
                0,
                priority_mask.trailing_zeros(),
                Self::ALL_SUBTREES_MASK,
            );
            if !joblet.is_null() {
                return joblet;
            }

            priority_mask &= priority_mask - 1;
        }

        ptr::null_mut()
    }
}
