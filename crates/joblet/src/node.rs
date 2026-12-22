// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The nodes of the tree.
//!
//! Every node is aligned and padded to [`FALSE_SHARING_SIZE`](crate::FALSE_SHARING_SIZE): a steal from another
//! thread must not invalidate the masks of a neighbor. Do not pack them tighter.

use core::ops::Deref;
use core::ptr;

use crate::joblet::Joblet;
use crate::sync::{AtomicPtr, AtomicU32, AtomicU64, Slot};

/// A value alone on its cache line.
#[cfg_attr(target_arch = "aarch64", repr(C, align(256)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(128)))]
pub struct CacheLine<T>(pub(crate) T);

impl<T> Deref for CacheLine<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

/// Returns the element of a priority.
#[inline(always)]
pub fn at_priority<T, const N: usize>(array: &[T; N], priority: u32) -> &T {
    joblet_assert!((priority as usize) < N, "priority out of range");

    // SAFETY: `Tree::add` and `Tree::add_batch` require a priority below N from their caller, and every other
    // priority in the crate comes from a loop over 0..N or from a bit of a mask below bit N.
    unsafe { array.get_unchecked(priority as usize) }
}

fn zeroed_masks<const N: usize>() -> [AtomicU64; N] {
    core::array::from_fn(|_| AtomicU64::new(0))
}

/// A leaf: one bit per entry. A subtree has `NUM_LEAF_NODES_PER_SUBTREE` of them.
#[repr(C)]
pub struct LeafMasks<const N: usize> {
    /// The entries that hold a joblet, per priority.
    pending_work: [AtomicU64; N],

    /// The entries that are free, whatever the priority. It shares the line of the work masks because both change
    /// together.
    pub(crate) free_joblets: AtomicU64,
}

pub type Leaf<const N: usize> = CacheLine<LeafMasks<N>>;

impl<const N: usize> LeafMasks<N> {
    pub(crate) fn new(free_joblets: u64) -> Self {
        Self {
            pending_work: zeroed_masks(),
            free_joblets: AtomicU64::new(free_joblets),
        }
    }

    #[inline(always)]
    pub(crate) fn pending_work(&self, priority: u32) -> &AtomicU64 {
        at_priority(&self.pending_work, priority)
    }
}

/// The masks of a subtree: one bit per leaf.
#[repr(C)]
pub struct SubtreeMasks<const N: usize> {
    /// The leaves that may hold a joblet, per priority.
    pending_work: [AtomicU64; N],

    /// The leaves that may hold a free entry. It shares the line of the work masks because both change rarely.
    pub(crate) free_leaves: AtomicU64,
}

/// The joblets that found no free entry. They sit on their own lines so that they never dirty the masks.
///
/// The lists are intrusive: the state word of each joblet links it to the next one.
#[repr(C)]
pub struct SpillLists<const N: usize> {
    /// Lock-free stacks of the joblets that producers push, with a loop on a compare-and-swap, so that a thread that
    /// stalls never blocks a priority. Null when empty.
    head: [AtomicPtr<Joblet>; N],

    /// First-in first-out lists, oldest first, that the holder of the claim moves the stacks to: it takes a whole stack
    /// with one exchange, reverses it, and appends it here.
    ///
    /// These are not atomic, because the claim serializes every access: an acquire takes it and a release returns it.
    drain_head: [Slot<*mut Joblet>; N],

    /// The last joblet of each drain list, which makes an append constant in time. It is null when the list is empty,
    /// so that an append never writes into a joblet that was already returned.
    drain_tail: [Slot<*mut Joblet>; N],

    /// Serializes the drain lists: 0 when unclaimed. A thread that loses it moves on and never blocks.
    ///
    /// Without it, a thread could read the successor from a joblet that another thread already returned and destroyed.
    pub(crate) claim: AtomicU32,

    /// The joblets in the stack and the drain list of each priority. The counts are here rather than in the tree so
    /// that the writes of an overflow stay on the spill lines of this subtree.
    num_spilled: [AtomicU32; N],

    /// The evictions in this subtree. They share the spill lines because every eviction spills.
    #[cfg(feature = "eviction_stats")]
    pub(crate) num_evictions: AtomicU64,
}

/// The counters of a subtree behind `CascadeStats`. They are on a line of their own, so that they never dirty the lines
/// of the masks, and absent without the feature.
#[cfg(feature = "cascade_stats")]
#[repr(C)]
#[expect(clippy::struct_field_names, reason = "the names of the C++ library")]
pub struct CascadeCounters {
    pub(crate) num_publish_to_subtree: AtomicU64,
    pub(crate) num_publish_to_root: AtomicU64,
    pub(crate) num_clear_to_subtree: AtomicU64,
    pub(crate) num_clear_to_root: AtomicU64,
}

/// A subtree, the home of one thread or more. A tree typically has one per thread.
///
/// The work masks and the mask of the free leaves have the first line. The spill lists follow on their own lines.
#[repr(C)]
pub struct Subtree<const N: usize> {
    masks: CacheLine<SubtreeMasks<N>>,
    pub(crate) spill: CacheLine<SpillLists<N>>,
    #[cfg(feature = "cascade_stats")]
    pub(crate) cascades: CacheLine<CascadeCounters>,
}

impl<const N: usize> Subtree<N> {
    pub(crate) fn new(free_leaves: u64) -> Self {
        Self {
            masks: CacheLine(SubtreeMasks {
                pending_work: zeroed_masks(),
                free_leaves: AtomicU64::new(free_leaves),
            }),
            spill: CacheLine(SpillLists {
                head: core::array::from_fn(|_| AtomicPtr::new(ptr::null_mut())),
                drain_head: core::array::from_fn(|_| Slot::new(ptr::null_mut())),
                drain_tail: core::array::from_fn(|_| Slot::new(ptr::null_mut())),
                claim: AtomicU32::new(0),
                num_spilled: core::array::from_fn(|_| AtomicU32::new(0)),
                #[cfg(feature = "eviction_stats")]
                num_evictions: AtomicU64::new(0),
            }),
            #[cfg(feature = "cascade_stats")]
            cascades: CacheLine(CascadeCounters {
                num_publish_to_subtree: AtomicU64::new(0),
                num_publish_to_root: AtomicU64::new(0),
                num_clear_to_subtree: AtomicU64::new(0),
                num_clear_to_root: AtomicU64::new(0),
            }),
        }
    }

    #[inline(always)]
    pub(crate) fn pending_work(&self, priority: u32) -> &AtomicU64 {
        at_priority(&self.masks.pending_work, priority)
    }

    #[inline(always)]
    pub(crate) fn free_leaves(&self) -> &AtomicU64 {
        &self.masks.free_leaves
    }

    #[inline(always)]
    pub(crate) fn num_spilled(&self, priority: u32) -> &AtomicU32 {
        at_priority(&self.spill.num_spilled, priority)
    }
}

impl<const N: usize> SpillLists<N> {
    #[inline(always)]
    pub(crate) fn head(&self, priority: u32) -> &AtomicPtr<Joblet> {
        at_priority(&self.head, priority)
    }

    #[inline(always)]
    pub(crate) fn drain_head(&self, priority: u32) -> &Slot<*mut Joblet> {
        at_priority(&self.drain_head, priority)
    }

    #[inline(always)]
    pub(crate) fn drain_tail(&self, priority: u32) -> &Slot<*mut Joblet> {
        at_priority(&self.drain_tail, priority)
    }
}

/// The subtrees that may hold spilled joblets, at any priority and per priority, on one line.
#[repr(C)]
pub struct SpilledMasks<const N: usize> {
    /// Every successful removal reads this one, so it sits on another line than the work masks of the root.
    ///
    /// A mask rather than a counter: in a full tree its bits stay set, and the line does not bounce between the
    /// threads.
    pub(crate) any_priority: AtomicU64,

    /// The queries and the boosts read these.
    by_priority: [AtomicU64; N],
}

/// The masks of the root, with one bit per subtree, or per domain in a tree of several domains.
///
/// A domain has the same masks, with one bit per subtree of that domain. A tree of one subtree has none: there, the
/// masks of the subtree are the top level.
#[repr(C)]
pub struct ParentMasks<const N: usize> {
    /// The children that may hold a joblet, one line per priority, so that the priorities do not share lines.
    pending_work: [CacheLine<AtomicU64>; N],
    spilled: CacheLine<SpilledMasks<N>>,

    /// The children that may hold a free entry, which the borrows read.
    ///
    /// It is only written when a child goes from full to not full or back, so a tree with room to spare never dirties
    /// this line.
    free: CacheLine<AtomicU64>,

    /// The children with an idle worker, unused without idle wakes.
    idle: CacheLine<AtomicU64>,
}

impl<const N: usize> ParentMasks<N> {
    pub(crate) fn new(free: u64) -> Self {
        Self {
            pending_work: core::array::from_fn(|_| CacheLine(AtomicU64::new(0))),
            spilled: CacheLine(SpilledMasks {
                any_priority: AtomicU64::new(0),
                by_priority: zeroed_masks(),
            }),
            free: CacheLine(AtomicU64::new(free)),
            idle: CacheLine(AtomicU64::new(0)),
        }
    }

    #[inline(always)]
    pub(crate) fn pending_work(&self, priority: u32) -> &AtomicU64 {
        let line: &CacheLine<AtomicU64> = at_priority(&self.pending_work, priority);
        line
    }

    #[inline(always)]
    pub(crate) fn spilled(&self) -> &AtomicU64 {
        &self.spilled.any_priority
    }

    #[inline(always)]
    pub(crate) fn spilled_at(&self, priority: u32) -> &AtomicU64 {
        at_priority(&self.spilled.by_priority, priority)
    }

    #[inline(always)]
    pub(crate) fn free(&self) -> &AtomicU64 {
        &self.free
    }

    #[inline(always)]
    pub(crate) fn idle(&self) -> &AtomicU64 {
        &self.idle
    }
}
