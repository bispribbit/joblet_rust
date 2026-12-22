// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Boosts: a heartbeat thread raises joblets that wait behind more important work by one priority at a time.
//!
//! See `boost.md` in `docs/details` of the C++ library.

#![expect(
    clippy::indexing_slicing,
    reason = "the indices are priorities below N, and this is not a hot path"
)]

use super::{FIRST_BOOSTED_PRIORITY, INVALID_INDEX, MAX_SUBTREES_PER_DOMAIN, Tree};
use crate::bits::{bit_range_mask, scan_bits_from};
use crate::boost_context::BoostContext;
use crate::settings::TreeSettings;
use crate::sync::{Acquire, Relaxed, likely};

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    /// Raises up to `num_joblets` joblets of every priority by one, where more important work keeps them waiting.
    ///
    /// Call it from a heartbeat thread to bound the wait of the lower priorities. It never raises into priority 0, so
    /// this compiles only for trees of three priorities or more, and it raises a joblet at most once per call. It goes
    /// on where the last call with this context stopped.
    ///
    /// Returns the number of joblets it raised. With [`IdleWake`](crate::IdleWake), follow up with
    /// [`idle_mask`](Self::idle_mask) when that is not 0.
    ///
    /// # Panics
    /// If the context belongs to another tree.
    pub fn boost_n(&self, context: &mut BoostContext<'_, N, S>, num_joblets: u32) -> u32 {
        const {
            assert!(
                N > FIRST_BOOSTED_PRIORITY as usize,
                "a tree of one or two priorities has nothing to raise"
            );
        };

        assert!(
            core::ptr::eq(self, context.tree),
            "the context is not bound to this tree"
        );

        let mut num_boosted = 0;

        // From the top, so that no joblet is raised twice.
        for priority in FIRST_BOOSTED_PRIORITY..N as u32 {
            // Nothing more important keeps this priority waiting.
            if !self.contains_below(priority) {
                continue;
            }

            // The spill lists go first once per period, and the resident joblets the other times.
            let num_boosts = &mut context.num_boosts_since_spilled_first[priority as usize];
            *num_boosts += 1;

            let is_spilled_first = *num_boosts == S::BOOST_SPILLED_FIRST_PERIOD;

            // The second store gets what the first one leaves of the budget.
            if is_spilled_first {
                *num_boosts = 0;

                let num_spilled = self.boost_spilled_joblets(context, priority, num_joblets);
                num_boosted += num_spilled;

                if num_spilled < num_joblets {
                    num_boosted +=
                        self.boost_resident_joblets(context, priority, num_joblets - num_spilled);
                }
            } else {
                let num_resident = self.boost_resident_joblets(context, priority, num_joblets);
                num_boosted += num_resident;

                if num_resident < num_joblets {
                    num_boosted +=
                        self.boost_spilled_joblets(context, priority, num_joblets - num_resident);
                }
            }
        }

        num_boosted
    }

    /// Raises resident joblets in the order of their entries, from the cursor on and then from the first entry.
    fn boost_resident_joblets(
        &self,
        context: &mut BoostContext<'_, N, S>,
        priority: u32,
        num_joblets: u32,
    ) -> u32 {
        let num_entries = self.nodes.num_entries;
        let cursor = context.cursor[priority as usize];
        let start_entry_index = if cursor < num_entries { cursor } else { 0 };

        let mut last_boosted = INVALID_INDEX;

        let mut num_boosted = self.boost_resident_joblets_in_range(
            priority,
            start_entry_index,
            num_entries,
            num_joblets,
            &mut last_boosted,
        );

        if num_boosted < num_joblets && start_entry_index != 0 {
            num_boosted += self.boost_resident_joblets_in_range(
                priority,
                0,
                start_entry_index,
                num_joblets - num_boosted,
                &mut last_boosted,
            );
        }

        // The next call goes on after the last joblet that this one raised.
        if last_boosted != INVALID_INDEX {
            context.cursor[priority as usize] = last_boosted + 1;
        }

        num_boosted
    }

    /// Raises resident joblets of the entries from `begin_entry_index` to before `end_entry_index`.
    fn boost_resident_joblets_in_range(
        &self,
        priority: u32,
        begin_entry_index: u32,
        end_entry_index: u32,
        num_joblets: u32,
        last_boosted: &mut u32,
    ) -> u32 {
        if begin_entry_index >= end_entry_index || num_joblets == 0 {
            return 0;
        }

        let last_entry_index = end_entry_index - 1;
        let begin_subtree_index = begin_entry_index / Self::NUM_JOBLETS_PER_SUBTREE;
        let last_subtree_index = last_entry_index / Self::NUM_JOBLETS_PER_SUBTREE;

        let mut num_boosted = 0;

        let mut boost_subtree = |subtree_index: u32| {
            num_boosted += self.boost_resident_joblets_in_subtree(
                priority,
                subtree_index,
                begin_entry_index,
                last_entry_index,
                num_joblets - num_boosted,
                last_boosted,
            );

            num_boosted < num_joblets
        };

        if Self::IS_SINGLE_SUBTREE {
            boost_subtree(0);
        } else if Self::IS_MULTI_DOMAIN {
            let root_mask = self.root().pending_work(priority).load(Acquire);

            self.visit_domain_subtrees(
                root_mask,
                begin_subtree_index,
                last_subtree_index,
                |domain_index| {
                    self.domain(domain_index)
                        .pending_work(priority)
                        .load(Acquire)
                },
                boost_subtree,
            );
        } else {
            let mut root_mask = self.root().pending_work(priority).load(Acquire)
                & bit_range_mask(begin_subtree_index, last_subtree_index + 1);

            while root_mask != 0 && boost_subtree(root_mask.trailing_zeros()) {
                root_mask &= root_mask - 1;
            }
        }

        num_boosted
    }

    /// Calls `visit` for the subtrees from `begin_subtree_index` to `last_subtree_index` that have a bit in the mask of
    /// their domain, in order, for as long as it returns true.
    fn visit_domain_subtrees(
        &self,
        root_mask: u64,
        begin_subtree_index: u32,
        last_subtree_index: u32,
        load_domain_mask: impl Fn(u32) -> u64,
        mut visit: impl FnMut(u32) -> bool,
    ) {
        let begin_domain_index = self.domain_of(begin_subtree_index);
        let last_domain_index = self.domain_of(last_subtree_index);

        let mut remaining_domains =
            root_mask & bit_range_mask(begin_domain_index, last_domain_index + 1);

        while remaining_domains != 0 {
            let domain_index = remaining_domains.trailing_zeros();
            remaining_domains &= remaining_domains - 1;

            let first_local = if domain_index == begin_domain_index {
                self.local_of(begin_subtree_index)
            } else {
                0
            };
            let end_local = if domain_index == last_domain_index {
                self.local_of(last_subtree_index) + 1
            } else {
                MAX_SUBTREES_PER_DOMAIN
            };

            let mut remaining_locals =
                load_domain_mask(domain_index) & bit_range_mask(first_local, end_local);

            while remaining_locals != 0 {
                if !visit(self.first_subtree_of(domain_index) + remaining_locals.trailing_zeros()) {
                    return;
                }

                remaining_locals &= remaining_locals - 1;
            }
        }
    }

    /// Raises resident joblets of one subtree, among the entries from `begin_entry_index` to `last_entry_index`.
    fn boost_resident_joblets_in_subtree(
        &self,
        priority: u32,
        subtree_index: u32,
        begin_entry_index: u32,
        last_entry_index: u32,
        num_joblets: u32,
        last_boosted: &mut u32,
    ) -> u32 {
        let first_entry_index = subtree_index * Self::NUM_JOBLETS_PER_SUBTREE;
        let first_leaf =
            begin_entry_index.saturating_sub(first_entry_index) / S::NUM_JOBLETS_PER_LEAF_NODE;
        let last_leaf = (last_entry_index - first_entry_index)
            .min(Self::NUM_JOBLETS_PER_SUBTREE - 1)
            / S::NUM_JOBLETS_PER_LEAF_NODE;

        let mut remaining_leaves = self
            .subtree(subtree_index)
            .pending_work(priority)
            .load(Acquire)
            & bit_range_mask(first_leaf, last_leaf + 1);

        let mut num_boosted = 0;

        while remaining_leaves != 0 && num_boosted < num_joblets {
            let leaf_bit = remaining_leaves.isolate_lowest_one();
            remaining_leaves ^= leaf_bit;

            let leaf_index =
                subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE + leaf_bit.trailing_zeros();
            let leaf_entry_index = leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE;
            let leaf = self.leaf(leaf_index);

            let first_joblet = begin_entry_index.saturating_sub(leaf_entry_index);
            let last_joblet =
                (last_entry_index - leaf_entry_index).min(S::NUM_JOBLETS_PER_LEAF_NODE - 1);

            // Relaxed, to pick candidates. Leave the stale bits of empty leaves to the removals.
            let leaf_mask = leaf.pending_work(priority).load(Relaxed)
                & bit_range_mask(first_joblet, last_joblet + 1);

            if leaf_mask == 0 {
                continue;
            }

            let wanted_mask = scan_bits_from(leaf_mask, u64::MAX, num_joblets - num_boosted);

            // Acquire hands what the add released on to the publish below.
            let old_leaf_mask = leaf.pending_work(priority).fetch_and(!wanted_mask, Acquire);
            let boosted_mask = old_leaf_mask & wanted_mask;

            if boosted_mask == 0 {
                continue;
            }

            // Publish first and clear second, so that the parents always show the work somewhere.
            self.publish_work_masks(leaf, leaf_index, boosted_mask, priority - 1);

            if old_leaf_mask == boosted_mask {
                self.clear_work_masks(priority, subtree_index, leaf, leaf_bit);
            }

            num_boosted += boosted_mask.count_ones();
            *last_boosted = leaf_entry_index + boosted_mask.ilog2();
        }

        num_boosted
    }

    /// Raises spilled joblets, oldest first in each subtree, from the subtree of the cursor on.
    fn boost_spilled_joblets(
        &self,
        context: &mut BoostContext<'_, N, S>,
        priority: u32,
        num_joblets: u32,
    ) -> u32 {
        // A relaxed hint.
        let spilled_children = self.spilled_children(priority);

        if likely(spilled_children == 0) || num_joblets == 0 {
            return 0;
        }

        let num_subtrees = self.nodes.num_subtrees;
        let spill_cursor = &mut context.spill_cursor[priority as usize];
        let start_subtree_index = *spill_cursor % num_subtrees;

        let mut num_boosted = 0;

        let mut boost_subtree = |subtree_index: u32| {
            let num_taken = self.boost_spilled_joblets_in_subtree(
                subtree_index,
                priority,
                num_joblets - num_boosted,
            );

            // The next call goes on after this subtree, so that the boosts spread over all of them.
            if num_taken != 0 {
                num_boosted += num_taken;
                *spill_cursor = subtree_index + 1;
            }

            num_boosted < num_joblets
        };

        if Self::IS_MULTI_DOMAIN {
            // From the subtree of the cursor to the last one, and then from the first one.
            let mut is_done = false;

            for (begin_index, end_index) in [
                (start_subtree_index, num_subtrees),
                (0, start_subtree_index),
            ] {
                if is_done || begin_index >= end_index {
                    break;
                }

                self.visit_domain_subtrees(
                    spilled_children,
                    begin_index,
                    end_index - 1,
                    |domain_index| self.spilled_subtrees_of_domain(domain_index, priority),
                    |subtree_index| {
                        is_done = !boost_subtree(subtree_index);
                        !is_done
                    },
                );
            }
        } else {
            for offset in 0..num_subtrees {
                let subtree_index = (start_subtree_index + offset) % num_subtrees;

                // Skip a subtree without spilled joblets at this priority, to leave its spill line alone.
                if spilled_children & (1 << subtree_index) != 0 && !boost_subtree(subtree_index) {
                    break;
                }
            }
        }

        num_boosted
    }
}
