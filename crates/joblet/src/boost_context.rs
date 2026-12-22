// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

use core::fmt;

use crate::settings::TreeSettings;
use crate::tree::Tree;

/// The state that a heartbeat thread hands to [`Tree::boost_n`].
///
/// It remembers where the last boost of each priority stopped, so that the next one goes on from there: the tree
/// does not record the age of its joblets. Unlike a [`ThreadContext`](crate::ThreadContext), it has no home subtree
/// and holds no entries. Give each heartbeat thread its own.
pub struct BoostContext<'tree, const N: usize, S: TreeSettings = crate::DefaultSettings> {
    pub(crate) tree: &'tree Tree<N, S>,

    /// The entry where the next scan of the resident joblets starts, per priority.
    pub(crate) cursor: [u32; N],

    /// The subtree where the next scan of the spill lists starts, per priority.
    pub(crate) spill_cursor: [u32; N],

    /// Counts up to [`TreeSettings::BOOST_SPILLED_FIRST_PERIOD`], per priority.
    pub(crate) num_boosts_since_spilled_first: [u32; N],
}

impl<'tree, const N: usize, S: TreeSettings> BoostContext<'tree, N, S> {
    /// Creates a context for `tree`. Compiles only for trees of three priorities or more, like [`Tree::boost_n`].
    pub const fn new(tree: &'tree Tree<N, S>) -> Self {
        const {
            assert!(
                N > crate::tree::FIRST_BOOSTED_PRIORITY as usize,
                "a tree of one or two priorities has nothing to raise"
            );
        };

        Self {
            tree,
            cursor: [0; N],
            spill_cursor: [0; N],
            num_boosts_since_spilled_first: [0; N],
        }
    }
}

impl<const N: usize, S: TreeSettings> fmt::Debug for BoostContext<'_, N, S> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BoostContext")
            .field("cursor", &self.cursor)
            .finish_non_exhaustive()
    }
}
