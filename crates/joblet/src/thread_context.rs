// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

use core::{fmt, ptr};

use crate::joblet::Joblet;
use crate::node::Leaf;
use crate::settings::TreeSettings;
use crate::sync::{Relaxed, Slot};
use crate::tree::Tree;

/// The state of the removals that serve a lower priority, see [`TreeSettings::STARVED_REMOVAL_PERIOD`].
pub struct StarvedRemovalState<const N: usize> {
    /// Removals left before the next check of the lower priorities, `u32::MAX` when the period is 0.
    pub(crate) countdown: u32,
    pub(crate) period: u32,
    /// The first priority that the next check looks at.
    pub(crate) next_priority: u32,
    /// One bit per priority: which of the spill lists (1) and the resident entries (0) goes first next time.
    pub(crate) spilled_first_mask: u32,
    /// These removals have their own bias, so that ordinary ones cannot lock them onto the same lanes.
    pub(crate) descent_bias: [u32; N],
    pub(crate) descent_residency: [u32; N],
}

/// The registration of a worker thread with a [`Tree`], and its caches.
///
/// Give each worker its own context. A context owns no joblets, so its thread can end while the joblets it added
/// wait in the tree. It does hold free entries of the tree, to save atomic operations on the free masks:
/// [`flush`](Self::flush) returns them, and so does dropping the context. Flush it before its thread parks.
///
/// A context borrows its tree, so the tree outlives it. A call with a context of another tree panics.
///
/// ```
/// # use joblet::{ThreadContext, Tree};
/// # fn run(_: core::ptr::NonNull<joblet::Joblet>) {}
/// # let tree: Tree<4> = Tree::new(2).unwrap();
/// std::thread::scope(|scope| {
///     for _ in 0..2 {
///         scope.spawn(|| {
///             let mut context = ThreadContext::new(&tree);
///             while let Some(joblet) = tree.try_remove(&mut context) {
///                 run(joblet);
///             }
///         });
///     }
/// });
/// ```
#[cfg_attr(target_arch = "aarch64", repr(C, align(256)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(128)))]
pub struct ThreadContext<'tree, const N: usize, S: TreeSettings = crate::DefaultSettings> {
    pub(crate) tree: &'tree Tree<N, S>,

    /// The home subtree of this thread.
    pub(crate) subtree_index: u32,

    /// Where the next removal starts to look, as a flat entry index. It moves on with every removal.
    pub(crate) descent_bias: u32,

    /// Where the next allocation starts to look: the entry that the last removal released.
    pub(crate) allocation_hint: u32,

    /// The removals in a row from the current leaf, which bound the stay in a leaf that never empties.
    pub(crate) descent_residency: u32,

    /// The leaf of the home subtree that adds take their entries from, null before the first one.
    pub(crate) cached_leaf: *const Leaf<N>,

    /// The entries of `cached_leaf`.
    pub(crate) cached_leaf_entries: *const Slot<*mut Joblet>,

    /// The free entries of `cached_leaf` that this thread owns.
    pub(crate) cached_entry_mask: u64,

    /// The index of `cached_leaf`.
    pub(crate) cached_leaf_index: u32,

    /// Not 0 after this thread lost a reservation, until its next bulk steal.
    pub(crate) bulk_steal_armed: u32,

    /// The leaf that the removals outside `cached_leaf` release their entries to, null when there is none.
    pub(crate) release_leaf: *const Leaf<N>,
    pub(crate) release_entry_mask: u64,
    pub(crate) release_leaf_index: u32,

    /// The last subtree lane of a root scan (high half) and its entry in the domain map (low half).
    pub(crate) lane_domain_cache: u32,

    pub(crate) starved_removal: StarvedRemovalState<N>,
}

// SAFETY: the pointers of a context lead to nodes of its tree, which is Sync, and nothing ties them to a thread.
unsafe impl<const N: usize, S: TreeSettings> Send for ThreadContext<'_, N, S> {}

/// Marks the leaf index of a cache that holds no leaf.
pub const NO_CACHED_LEAF: u32 = u32::MAX;

impl<'tree, const N: usize, S: TreeSettings> ThreadContext<'tree, N, S> {
    /// Binds a context to the next subtree of the tree, round robin.
    #[inline]
    pub fn new(tree: &'tree Tree<N, S>) -> Self {
        Self::with_subtree(tree, tree.register_thread())
    }

    /// Binds a context to the subtree `subtree_index`, modulo the number of subtrees.
    ///
    /// Several contexts may share a subtree.
    pub fn with_subtree(tree: &'tree Tree<N, S>, subtree_index: u32) -> Self {
        let num_subtrees = tree.num_subtrees();

        // The quotient sets the threads that share a subtree apart.
        let owned_subtree_index = subtree_index % num_subtrees;
        let alias_index = subtree_index / num_subtrees;
        let bias = Tree::<N, S>::BIAS.make_bias(owned_subtree_index, alias_index);

        Self {
            tree,
            subtree_index: owned_subtree_index,
            descent_bias: bias,
            allocation_hint: bias,
            descent_residency: 0,
            cached_leaf: ptr::null(),
            cached_leaf_entries: ptr::null(),
            cached_entry_mask: 0,
            cached_leaf_index: owned_subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE
                + Tree::<N, S>::BIAS.leaf_lane(bias),
            bulk_steal_armed: 0,
            release_leaf: ptr::null(),
            release_entry_mask: 0,
            release_leaf_index: NO_CACHED_LEAF,
            lane_domain_cache: u32::MAX,
            starved_removal: StarvedRemovalState {
                countdown: countdown_from(S::STARVED_REMOVAL_PERIOD),
                period: S::STARVED_REMOVAL_PERIOD,
                next_priority: 0,
                spilled_first_mask: 0,
                descent_bias: [bias; N],
                descent_residency: [0; N],
            },
        }
    }

    /// Returns the tree of this context.
    #[inline]
    pub const fn tree(&self) -> &'tree Tree<N, S> {
        self.tree
    }

    /// Returns the index of the home subtree of this context.
    #[inline]
    pub const fn subtree_index(&self) -> u32 {
        self.subtree_index
    }

    /// Returns the free entries that this context holds to the tree.
    ///
    /// Call it before the thread parks, and before [`Tree::stats`].
    #[inline]
    pub fn flush(&mut self) {
        if self.cached_entry_mask | self.release_entry_mask != 0 {
            self.tree.flush_free_entry_cache(self);
        }
    }

    /// Sets how often this thread serves a lower priority: one removal in `period`, or never when it is 0.
    ///
    /// Compiles only when [`TreeSettings::STARVED_REMOVAL_PERIOD`] is not 0.
    pub const fn set_starved_removal_period(&mut self, period: u32) {
        const {
            assert!(
                S::STARVED_REMOVAL_PERIOD != 0,
                "the settings of the tree turn starved removals off"
            );
        };

        self.starved_removal.period = period;
        self.starved_removal.countdown = countdown_from(period);
    }

    /// Returns how often this thread serves a lower priority, 0 for never.
    pub const fn starved_removal_period(&self) -> u32 {
        self.starved_removal.period
    }
}

/// Returns the countdown of a period. 0 disables it: the value for it never runs out in practice, and
/// [`Tree::try_remove`] copes when it does.
#[inline(always)]
pub const fn countdown_from(period: u32) -> u32 {
    if period != 0 { period } else { u32::MAX }
}

impl<const N: usize, S: TreeSettings> Drop for ThreadContext<'_, N, S> {
    #[inline]
    fn drop(&mut self) {
        self.flush();
    }
}

impl<const N: usize, S: TreeSettings> fmt::Debug for ThreadContext<'_, N, S> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ThreadContext")
            .field("subtree_index", &self.subtree_index)
            .field(
                "num_cached_entries",
                &(self.cached_entry_mask.count_ones() + self.release_entry_mask.count_ones()),
            )
            .finish_non_exhaustive()
    }
}

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    #[inline]
    fn register_thread(&self) -> u32 {
        self.num_registered_threads().fetch_add(1, Relaxed)
    }
}
