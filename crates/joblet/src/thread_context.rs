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
///
/// Nothing uses it when that setting is 0. Otherwise every removal updates it, on the same line as the rest of the
/// context at four priorities.
pub struct StarvedRemovalState<const N: usize> {
    /// Removals left before the next check of the lower priorities, `u32::MAX` when the period is 0.
    pub(crate) countdown: u32,
    /// The period of this context, which starts at the one of the settings.
    pub(crate) period: u32,
    /// The first priority that the next check looks at.
    pub(crate) next_priority: u32,
    /// One bit per priority: which of the spill lists (1) and the resident entries (0) goes first next time. It flips
    /// every time.
    pub(crate) spilled_first_mask: u32,
    /// These removals have their own bias, so that ordinary ones cannot lock them onto the same lanes.
    pub(crate) descent_bias: [u32; N],
    /// The `descent_residency` that goes with each `descent_bias`.
    pub(crate) descent_residency: [u32; N],
}

/// The registration of a worker thread with a [`Tree`], and its caches.
///
/// Give each worker its own context. A context owns no joblets, so its thread can end while the joblets it added
/// wait in the tree. It does hold free entries of the tree, to save atomic operations on the free masks:
/// [`flush`](Self::flush) returns them, and so does dropping the context. Flush it before its thread parks, or when it
/// outlives its work.
///
/// A context borrows its tree, so the tree outlives it. Its generic parameters are those of its tree, so the compiler
/// rejects a mismatch in priority count or settings. A call with a context of another tree of the same type panics, see
/// [`TreeSettings::CONTEXT_VALIDATION`].
///
/// A context is aligned and padded to [`FALSE_SHARING_SIZE`](crate::FALSE_SHARING_SIZE), so that two threads never
/// share a line, even when their contexts are in one array.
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

    /// The home subtree of this thread, which it adds to and drains first.
    pub(crate) subtree_index: u32,

    /// Where the next removal starts to look, as a flat entry index. It moves on with every removal, which spreads the
    /// work across leaves and subtrees. A stale value is safe, because this is only a start.
    pub(crate) descent_bias: u32,

    /// Where the next allocation starts to look: the entry that the last removal released.
    ///
    /// A removal sets this to its entry, and `descent_bias` to one past it, or to the next leaf: the next removal must
    /// move on from the entry that this one took, while an allocation prefers it, because it is likely free, and warm
    /// in the cache.
    pub(crate) allocation_hint: u32,

    /// The removals in a row from the current leaf, which bound the stay in a leaf that never empties.
    ///
    /// The leaf lane of `descent_bias` only advances when the joblet lane wraps, so such a leaf could hold a thread
    /// forever. After `MAX_LEAF_RESIDENCY` removals, the tree advances the leaf lane by hand.
    pub(crate) descent_residency: u32,

    /// The leaf of the home subtree that adds take their entries from, null before the first one and after a flush.
    ///
    /// One compare with it tells a removal whether its entry belongs in this cache. The pointers come before the
    /// indices so that the fields pack without a gap.
    pub(crate) cached_leaf: *const Leaf<N>,

    /// The first of the entries of `cached_leaf`. An add writes through it without loading where the entries of the
    /// tree are.
    pub(crate) cached_leaf_entries: *const Slot<*mut Joblet>,

    /// The free entries of `cached_leaf` that this thread owns.
    ///
    /// Pairs of adds and removals take and return bits here, without atomic updates of the free masks. When it is 0 the
    /// cache may still have a leaf: the next removal from that leaf refills it, also without an atomic.
    pub(crate) cached_entry_mask: u64,

    /// The index of `cached_leaf` in the tree. It means nothing while `cached_leaf` is null.
    pub(crate) cached_leaf_index: u32,

    /// Not 0 after this thread lost a reservation, until its next bulk steal.
    ///
    /// A lost reservation shows that thieves contend, at no extra cost. The bulk steal then breaks up the convoy on the
    /// leaf of the victim.
    pub(crate) bulk_steal_armed: u32,

    /// The leaf that the removals outside `cached_leaf` release their entries to, null when there is none.
    ///
    /// This second cache follows a drain from leaf to leaf, and returns its entries once per leaf instead of once per
    /// entry. An add never takes from it directly: it moves the whole cache into the first one, and only when the leaf
    /// is in the home subtree. Unused when [`TreeSettings::FREE_ENTRY_RELEASE_CACHE`] is false.
    pub(crate) release_leaf: *const Leaf<N>,
    /// The free entries of `release_leaf` that this thread owns.
    pub(crate) release_entry_mask: u64,
    /// The index of `release_leaf`, or [`NO_CACHED_LEAF`]. Unused when [`TreeSettings::FREE_ENTRY_CACHE_BY_POINTER`] is
    /// true.
    pub(crate) release_leaf_index: u32,

    /// The last subtree lane of a root scan (high half) and its entry in the domain map (low half).
    ///
    /// It saves a load from the map while the lane does not change. Only trees of several domains use it.
    pub(crate) lane_domain_cache: u32,

    pub(crate) starved_removal: StarvedRemovalState<N>,
}

// SAFETY: the pointers of a context lead to nodes of its tree, which is Sync, and nothing ties them to a thread.
unsafe impl<const N: usize, S: TreeSettings> Send for ThreadContext<'_, N, S> {}

/// Marks the leaf index of a cache that holds no leaf. The largest index is 262143, so no leaf has this one.
pub const NO_CACHED_LEAF: u32 = u32::MAX;

impl<'tree, const N: usize, S: TreeSettings> ThreadContext<'tree, N, S> {
    /// Binds a context to the next subtree of the tree, round robin. Create one per worker thread.
    #[inline]
    pub fn new(tree: &'tree Tree<N, S>) -> Self {
        Self::with_subtree(tree, tree.register_thread())
    }

    /// Binds a context to the subtree `subtree_index`, modulo the number of subtrees.
    ///
    /// Several contexts may share a subtree. Those with the same `subtree_index` start at the same place in it, by
    /// design.
    pub fn with_subtree(tree: &'tree Tree<N, S>, subtree_index: u32) -> Self {
        let num_subtrees = tree.num_subtrees();

        // Wrap the indices past the last subtree, for an index of the caller and for the count of `new` alike. The
        // quotient sets the threads that share a subtree apart: they start at different leaves and entries.
        let owned_subtree_index = subtree_index % num_subtrees;
        let alias_index = subtree_index / num_subtrees;
        // The subtree lane steers the steals, so it starts at our own subtree.
        let bias = Tree::<N, S>::BIAS.make_bias(owned_subtree_index, alias_index);

        Self {
            tree,
            subtree_index: owned_subtree_index,
            descent_bias: bias,
            // The same place as the bias. The first removal points the hint at its entry, and moves the bias past it.
            allocation_hint: bias,
            descent_residency: 0,
            // The add cache has no entries until the first add refills it, from the leaf of the hint if it can. The
            // release cache has no leaf yet, because the first removal can land in any.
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
                // Every priority starts at the place where the ordinary removals start.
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
    /// Call it before the thread parks, and before [`Tree::stats`], whose counts only balance once every context is
    /// flushed. Does nothing if the context holds no entries.
    #[inline]
    pub fn flush(&mut self) {
        // Leave the tree alone when there is nothing to return.
        if self.cached_entry_mask | self.release_entry_mask != 0 {
            self.tree.flush_free_entry_cache(self);
        }
    }

    /// Sets how often this thread serves a lower priority: one removal in `period`, or never when it is 0.
    ///
    /// The period starts at [`TreeSettings::STARVED_REMOVAL_PERIOD`]. This compiles only when that is not 0. A period
    /// of 0 keeps strict priority order for this thread.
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
    /// Returns the cached free entries to the tree.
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
    /// Returns the number of threads registered before this one. [`ThreadContext::with_subtree`] wraps it onto a
    /// subtree.
    #[inline]
    fn register_thread(&self) -> u32 {
        self.num_registered_threads().fetch_add(1, Relaxed)
    }
}
