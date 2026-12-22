// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

use core::fmt;

use crate::settings::TreeSettings;
use crate::tree::Tree;

/// The state that a heartbeat thread hands to [`Tree::boost_n`].
///
/// The tree uses strict priority order: while more important joblets wait, workers do not take the others. A heartbeat
/// thread calls [`Tree::boost_n`] to raise the less important joblets by one priority, which bounds their wait. The
/// caller chooses how often to boost and how many joblets to raise:
///
/// ```text
/// let mut context = BoostContext::new(&tree);
///
/// while is_running() {
///     tree.boost_n(&mut context, 8);
///     std::thread::sleep(Duration::from_millis(1));
/// }
/// ```
///
/// The tree does not record the age of its joblets, so a boost cannot select the oldest one. Instead, this context
/// remembers where the last boost of each priority stopped, and whose turn it is between the spill lists and the
/// resident joblets. The next boost goes on from there, which spreads the boosts across the tree.
///
/// Unlike a [`ThreadContext`](crate::ThreadContext), it has no home subtree and holds no free entries: a heartbeat
/// thread does not add or remove joblets. Give each heartbeat thread its own.
///
/// Its generic parameters are those of its tree, so the compiler rejects a mismatch in priority count or settings.
pub struct BoostContext<'tree, const N: usize, S: TreeSettings = crate::DefaultSettings> {
    pub(crate) tree: &'tree Tree<N, S>,

    /// The entry where the next scan of the resident joblets starts, per priority.
    ///
    /// A boost looks at the entries in the order of their indices from here, and wraps once at the end of the tree. It
    /// then sets this to one past the last entry that it raised. A stale index is safe, because this is only a start.
    pub(crate) cursor: [u32; N],

    /// The subtree where the next scan of the spill lists starts, per priority.
    ///
    /// This is separate from `cursor` because a priority with only spilled joblets does not move that one: without
    /// this, every boost would start at the same subtree.
    pub(crate) spill_cursor: [u32; N],

    /// Counts up to [`TreeSettings::BOOST_SPILLED_FIRST_PERIOD`], per priority.
    ///
    /// The boost that reaches it scans the spill lists before the resident joblets, and starts again at 0. Without this
    /// turn, steady resident work can keep the spilled joblets from every boost.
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

        // The cursors start at 0 because usually a single heartbeat thread drives the boosts.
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
