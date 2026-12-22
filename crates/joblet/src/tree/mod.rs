// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The tree, split like the implementation headers of the C++ library.
//!
//! Protocols that every file relies on (the `docs/details` folder of the C++ library explains them at length):
//!
//!  * **A set bit of a parent mask may lie, a clear one may not.** Whoever clears a parent bit re-checks the child
//!    afterwards and restores the bit when work appeared. A publish writes the parent when the child was empty, from
//!    the value that its own read-modify-write returned. Parent writes are never guarded by a load.
//!  * **An entry has one owner.** Clearing a bit of a leaf mask with `fetch_and(Acquire)` hands the entry to the thread
//!    that saw the bit set. That thread alone may touch the slot of the entry, until it sets a bit of the leaf
//!    again with `fetch_add(Release)`.
//!  * **The spill claim** serializes the drain lists of a subtree and the links of the joblets on them.
//!
//! The private methods trust their arguments: subtree, leaf and entry indices come from bits of the masks, which
//! never have a bit set past the end of their level, or from contexts, which are bound to a subtree of their tree.
//! Debug builds check this. The hot paths are functions without a stack frame that jump to their cold paths, so the
//! `inline` attributes and the shape of the signatures matter: see `docs/PORTING.md`.

#![expect(
    clippy::indexing_slicing,
    reason = "only the domain sizes of a constructor are indexed, below their length"
)]
#![expect(
    clippy::cast_ptr_alignment,
    reason = "the payload is aligned to a line, and so is every array in it"
)]

use core::marker::PhantomData;
use core::mem::{MaybeUninit, align_of, size_of};
use core::ops::Deref;
use core::ptr::{self, NonNull};

use crate::bits::{BiasLayout, low_bits_mask};
use crate::joblet::Joblet;
use crate::node::{CacheLine, Leaf, LeafMasks, ParentMasks, Subtree};
use crate::settings::{
    DefaultSettings, MultiDomain, Root, RootStorage, Topology, TopologyKind, TreeSettings,
};
#[cfg(feature = "cascade_stats")]
use crate::stats::CascadeStats;
use crate::stats::TreeStats;
use crate::sync::{AtomicU32, AtomicU64, Relaxed, Slot};
use crate::{FALSE_SHARING_SIZE, HAS_ASSERT_CHECKS, MAX_PRIORITIES};

mod add;
mod boost;
mod drain;
mod free_entries;
mod idle;
mod masked_removal;
mod removal;
mod spill;
mod starved_removal;
mod work_masks;

/// Marks an allocation that failed, and no subtree at all: 0 is a valid index.
const INVALID_INDEX: u32 = u32::MAX;

/// The most subtrees of a domain, and the most domains of a tree.
const MAX_SUBTREES_PER_DOMAIN: u32 = 64;
const MAX_DOMAINS: u32 = 64;

/// The layout of an entry of the domain map: the domain in the high bits and the local index in the low 6 bits.
const DOMAIN_MAP_SHIFT: u32 = 6;
const DOMAIN_LOCAL_MASK: u32 = (1 << DOMAIN_MAP_SHIFT) - 1;

/// Boosts never raise into priority 0, so priority 1 is never raised, and trees of fewer than 3 priorities have none.
pub const FIRST_BOOSTED_PRIORITY: u32 = 2;

/// A concurrent, strict-priority work tree with priorities `0..N`, 0 the most important.
///
/// Threads add joblets with [`add`](Self::add) and take them with [`try_remove`](Self::try_remove), through a
/// [`ThreadContext`](crate::ThreadContext) each. An add never fails: once every entry is taken, the tree links the
/// joblets that are left over into lists. Removals are best effort: a miss does not prove that the tree is empty
/// while other threads work on it.
///
/// Each context has a home subtree. Its thread adds to that one and drains it first, and steals from the others when it
/// is empty.
///
/// The number of priorities and the settings are part of the type, so that contexts match their tree at compile time.
/// See [`Priority`](crate::Priority) for optional names of four priorities, and [`TreeSettings`] for the options.
///
/// Priority order is strict by default, so steady work at a high priority starves the lower ones. Call
/// [`boost_n`](Self::boost_n) from a heartbeat thread, or set
/// [`STARVED_REMOVAL_PERIOD`](TreeSettings::STARVED_REMOVAL_PERIOD), to bound that wait.
///
/// The tree does not own its joblets: remove them all before it is dropped. Debug builds check that.
#[repr(C)]
pub struct Tree<const N: usize, S: TreeSettings = DefaultSettings> {
    /// The masks above the subtrees, or the only subtree itself.
    root: Root<N, S>,
    nodes: CacheLine<Nodes<N>>,
    /// Hands out the home subtrees to the contexts, round robin.
    num_registered_threads: CacheLine<AtomicU32>,
    _settings: PhantomData<fn() -> S>,
}

/// Where the nodes are. Nothing writes to this line after construction.
#[repr(C)]
struct Nodes<const N: usize> {
    /// Null with one subtree, which is part of the root.
    subtrees: *mut Subtree<N>,
    leaves: *mut Leaf<N>,
    entries: *mut Slot<*mut Joblet>,
    num_subtrees: u32,
    num_leaves: u32,
    num_entries: u32,
    /// The allocated payload belongs to the tree, which frees it when it is dropped. False for [`Tree::new_in`].
    owns_payload: bool,

    // The rest is only used with several domains.
    num_domains: u32,
    /// One `ParentMasks` per domain, `DOMAIN_STRIDE_SHIFT` apart.
    domains: *mut u8,
    /// The domain (high bits) and the index in that domain (low 6 bits) of each subtree.
    subtree_domain_map: *mut u16,
    /// The index of the first subtree of each domain.
    domain_first_subtree: *mut u16,
}

// SAFETY: the nodes are atomics, and slots that the reservation protocol hands from one thread to another. The
// joblets in a tree may be used from any thread, which `Tree::add` requires of its caller.
#[expect(
    clippy::non_send_fields_in_send_ty,
    reason = "the bounds of the root are the ones of this impl"
)]
unsafe impl<const N: usize, S: TreeSettings> Send for Tree<N, S> {}
// SAFETY: see above.
unsafe impl<const N: usize, S: TreeSettings> Sync for Tree<N, S> {}

/// The byte offsets of the arrays of a payload, and its size. Every array starts on its own line.
#[derive(Clone, Copy)]
struct PayloadLayout {
    /// The domains come before this one, at the start of the payload.
    subtrees: usize,
    leaves: usize,
    entries: usize,
    /// The domain of each subtree, and right behind it the first subtree of each domain.
    domain_map: usize,
    size: usize,
}

const fn pad_to_line(size: usize) -> usize {
    size.next_multiple_of(FALSE_SHARING_SIZE)
}

/// The sizes of the domains of a tree.
#[derive(Clone, Copy)]
enum DomainSizes<'a> {
    /// Domains of 64 subtrees, and a last one with the rest.
    Uniform,
    Explicit(&'a [u32]),
}

impl DomainSizes<'_> {
    const fn num_domains(self, num_subtrees: u32) -> u32 {
        match self {
            Self::Uniform => num_subtrees.div_ceil(MAX_SUBTREES_PER_DOMAIN),
            Self::Explicit(sizes) => sizes.len() as u32,
        }
    }

    fn domain_size(self, num_subtrees: u32, domain_index: u32) -> u32 {
        match self {
            Self::Uniform => {
                (num_subtrees - domain_index * MAX_SUBTREES_PER_DOMAIN).min(MAX_SUBTREES_PER_DOMAIN)
            }
            Self::Explicit(sizes) => sizes[domain_index as usize],
        }
    }
}

/// Returns the number of subtrees of a domain layout, or 0 if it is not valid.
const fn count_domain_subtrees(domain_sizes: &[u32]) -> u32 {
    if domain_sizes.len() > MAX_DOMAINS as usize {
        return 0;
    }

    let mut num_subtrees = 0;
    let mut index = 0;

    while index < domain_sizes.len() {
        if domain_sizes[index] == 0 || domain_sizes[index] > MAX_SUBTREES_PER_DOMAIN {
            return 0;
        }

        num_subtrees += domain_sizes[index];
        index += 1;
    }

    num_subtrees
}

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    /// The mask with one bit per priority: bit P is priority P.
    pub const ALL_PRIORITIES_MASK: u32 = (1 << N) - 1;

    /// The steal mask that allows every subtree, or every domain of a tree of several.
    pub const ALL_SUBTREES_MASK: u64 = u64::MAX;

    /// The most subtrees that a tree with this topology can have: 1, 64 or 4096. More threads than that share subtrees.
    pub const MAX_SUBTREES: u32 = S::Topology::KIND.max_subtrees();

    /// The joblets that a subtree holds before it borrows entries, evicts, or spills.
    pub const NUM_JOBLETS_PER_SUBTREE: u32 =
        S::NUM_LEAF_NODES_PER_SUBTREE * S::NUM_JOBLETS_PER_LEAF_NODE;

    /// The free entries that a context takes when its cache runs out: a small run, so that a refill does not mark the
    /// leaf as full right away. Removals from that leaf can grow the cache up to a whole leaf.
    pub const NUM_CACHED_FREE_ENTRIES: u32 = 8;

    /// The alignment of the buffer that [`new_in`](Self::new_in) needs.
    pub const BUFFER_ALIGNMENT: usize = FALSE_SHARING_SIZE;

    const IS_SINGLE_SUBTREE: bool = matches!(S::Topology::KIND, TopologyKind::SingleSubtree);
    const IS_MULTI_DOMAIN: bool = matches!(S::Topology::KIND, TopologyKind::MultiDomain);

    // One bit per leaf of a subtree, and one bit per entry of a leaf.
    const ALL_LEAVES_MASK: u64 = low_bits_mask(S::NUM_LEAF_NODES_PER_SUBTREE);
    const ALL_JOBLETS_MASK: u64 = low_bits_mask(S::NUM_JOBLETS_PER_LEAF_NODE);

    pub(crate) const BIAS: BiasLayout = BiasLayout::new(
        S::NUM_LEAF_NODES_PER_SUBTREE,
        S::NUM_JOBLETS_PER_LEAF_NODE,
        Self::MAX_SUBTREES,
    );

    /// The bytes from one domain to the next: a power of 2, so that finding one is a shift.
    const DOMAIN_STRIDE_SHIFT: u32 = size_of::<ParentMasks<N>>()
        .next_power_of_two()
        .trailing_zeros();

    /// Rejects at compile time what the C++ library rejects with `static_assert` and concepts.
    const VALIDATE: () = {
        assert!(N >= 1, "a tree needs at least one priority");
        assert!(
            N <= MAX_PRIORITIES,
            "a tree has at most MAX_PRIORITIES priorities"
        );
        // Checks the counts of leaves and entries. Without this, only a context would evaluate the constant.
        let _: BiasLayout = Self::BIAS;
        assert!(
            S::BOOST_SPILLED_FIRST_PERIOD >= 1,
            "BOOST_SPILLED_FIRST_PERIOD must be at least 1"
        );
        assert!(
            S::STARVED_REMOVAL_PERIOD == 0 || N > FIRST_BOOSTED_PRIORITY as usize,
            "a tree of one or two priorities has no priority to serve below priority 1"
        );
        assert!(
            align_of::<Self>() == FALSE_SHARING_SIZE,
            "a tree is aligned to a line"
        );

        if cfg!(not(loom)) {
            assert!(
                size_of::<Leaf<N>>() == FALSE_SHARING_SIZE,
                "the masks of a leaf have to share one line"
            );
        }
    };

    /// Lays out the arrays of a payload, each padded to a line. The subtree of a tree of one is in the tree object, so
    /// its array is empty, and only a tree of several domains has the arrays for these.
    const fn payload_layout(num_domains: u32, num_subtrees: u32) -> PayloadLayout {
        let num_subtrees = num_subtrees as usize;
        let num_leaves = num_subtrees * S::NUM_LEAF_NODES_PER_SUBTREE as usize;
        let num_entries = num_subtrees * Self::NUM_JOBLETS_PER_SUBTREE as usize;

        let subtrees = if Self::IS_MULTI_DOMAIN {
            (num_domains as usize) << Self::DOMAIN_STRIDE_SHIFT
        } else {
            0
        };
        let leaves = subtrees
            + if Self::IS_SINGLE_SUBTREE {
                0
            } else {
                pad_to_line(num_subtrees * size_of::<Subtree<N>>())
            };
        let entries = leaves + pad_to_line(num_leaves * size_of::<Leaf<N>>());
        let domain_map = entries + pad_to_line(num_entries * size_of::<Slot<*mut Joblet>>());
        let size = domain_map
            + if Self::IS_MULTI_DOMAIN {
                pad_to_line((num_subtrees + num_domains as usize) * size_of::<u16>())
            } else {
                0
            };

        PayloadLayout {
            subtrees,
            leaves,
            entries,
            domain_map,
            size,
        }
    }

    /// Clamps the count of a tree of one subtree to 1, and returns 0 when a tree cannot have that many.
    const fn checked_num_subtrees(num_subtrees: u32) -> u32 {
        if Self::IS_SINGLE_SUBTREE {
            if num_subtrees != 0 { 1 } else { 0 }
        } else if num_subtrees <= Self::MAX_SUBTREES {
            num_subtrees
        } else {
            0
        }
    }

    /// Returns the size of the buffer that [`new_in`](Self::new_in) needs, at compile time if you like.
    ///
    /// # Panics
    /// If the tree cannot have that many subtrees.
    pub const fn size_in(num_subtrees: u32) -> usize {
        const { Self::VALIDATE };

        let num_subtrees = Self::checked_num_subtrees(num_subtrees);
        assert!(
            num_subtrees != 0,
            "the number of subtrees must be from 1 to MAX_SUBTREES"
        );

        let num_domains = DomainSizes::Uniform.num_domains(num_subtrees);
        size_of::<Self>() + Self::payload_layout(num_domains, num_subtrees).size
    }

    /// Creates a tree with `num_subtrees` subtrees, usually one per worker thread, in one allocation.
    ///
    /// A [`MultiDomain`] tree gets domains of 64 subtrees, with the rest in the last one: see
    /// [`with_domains`](Self::with_domains) to choose them. A [`SingleSubtree`](crate::SingleSubtree) tree has one
    /// subtree whatever the count.
    ///
    /// Returns `None` when `num_subtrees` is 0 or more than [`MAX_SUBTREES`](Self::MAX_SUBTREES), and when the
    /// allocation fails.
    #[cfg(feature = "alloc")]
    pub fn new(num_subtrees: u32) -> Option<Self> {
        Self::allocate(
            Self::checked_num_subtrees(num_subtrees),
            DomainSizes::Uniform,
        )
    }

    #[cfg(feature = "alloc")]
    fn allocate(num_subtrees: u32, domain_sizes: DomainSizes<'_>) -> Option<Self> {
        const { Self::VALIDATE };

        if num_subtrees == 0 {
            return None;
        }

        let layout = Self::allocation_layout(domain_sizes.num_domains(num_subtrees), num_subtrees);

        // SAFETY: every tree has leaves, so the size is not 0.
        let payload = NonNull::new(unsafe { alloc::alloc::alloc(layout) })?;

        // SAFETY: the allocation has the size and the alignment of the payload, and the tree owns it from now on.
        Some(unsafe { Self::build(payload, true, num_subtrees, domain_sizes) })
    }

    #[cfg(feature = "alloc")]
    fn allocation_layout(num_domains: u32, num_subtrees: u32) -> core::alloc::Layout {
        let size = Self::payload_layout(num_domains, num_subtrees).size;

        core::alloc::Layout::from_size_align(size, Self::BUFFER_ALIGNMENT)
            .expect("the payload is far below isize::MAX")
    }

    /// Creates a tree in a buffer of yours, without allocating.
    ///
    /// Returns `None` when `num_subtrees` is 0 or more than [`MAX_SUBTREES`](Self::MAX_SUBTREES), and when the buffer
    /// is smaller than [`size_in`](Self::size_in) or not aligned to [`BUFFER_ALIGNMENT`](Self::BUFFER_ALIGNMENT).
    pub fn new_in(
        buffer: &mut [MaybeUninit<u8>],
        num_subtrees: u32,
    ) -> Option<TreeInPlace<'_, N, S>> {
        Self::build_in(
            buffer,
            Self::checked_num_subtrees(num_subtrees),
            DomainSizes::Uniform,
        )
    }

    fn build_in<'buffer>(
        buffer: &'buffer mut [MaybeUninit<u8>],
        num_subtrees: u32,
        domain_sizes: DomainSizes<'_>,
    ) -> Option<TreeInPlace<'buffer, N, S>> {
        const { Self::VALIDATE };

        if num_subtrees == 0 {
            return None;
        }

        let payload_size =
            Self::payload_layout(domain_sizes.num_domains(num_subtrees), num_subtrees).size;
        let tree = buffer.as_mut_ptr().cast::<Self>();

        if !tree.is_aligned() || buffer.len() < size_of::<Self>() + payload_size {
            return None;
        }

        // SAFETY: the buffer holds the tree and then the payload, and the size of a tree is a multiple of its
        // alignment. The buffer is borrowed for as long as the result lives.
        unsafe {
            let payload = NonNull::new_unchecked(tree.add(1).cast::<u8>());
            tree.write(Self::build(payload, false, num_subtrees, domain_sizes));

            Some(TreeInPlace {
                tree: NonNull::new_unchecked(tree),
                _buffer: PhantomData,
            })
        }
    }

    /// Builds the nodes in the payload, and the tree on top of them.
    ///
    /// # Safety
    /// The payload must have the size and the alignment that [`Self::payload_layout`] asks for, and belong to the
    /// tree for as long as it lives. It must come from the global allocator when `owns_payload` is set.
    /// `num_subtrees` must be valid, and the sum of `domain_sizes`.
    unsafe fn build(
        payload: NonNull<u8>,
        owns_payload: bool,
        num_subtrees: u32,
        domain_sizes: DomainSizes<'_>,
    ) -> Self {
        let num_domains = if Self::IS_MULTI_DOMAIN {
            domain_sizes.num_domains(num_subtrees)
        } else {
            0
        };
        let layout = Self::payload_layout(num_domains, num_subtrees);

        let payload = payload.as_ptr();
        let num_leaves = num_subtrees * S::NUM_LEAF_NODES_PER_SUBTREE;
        let num_entries = num_subtrees * Self::NUM_JOBLETS_PER_SUBTREE;

        // SAFETY: the offsets and the lengths of the arrays are the ones that `payload_layout` made room for.
        let nodes = unsafe {
            Nodes {
                subtrees: if Self::IS_SINGLE_SUBTREE {
                    ptr::null_mut()
                } else {
                    payload.add(layout.subtrees).cast()
                },
                leaves: payload.add(layout.leaves).cast::<Leaf<N>>(),
                entries: payload.add(layout.entries).cast::<Slot<*mut Joblet>>(),
                num_subtrees,
                num_leaves,
                num_entries,
                owns_payload,
                num_domains,
                domains: if Self::IS_MULTI_DOMAIN {
                    payload
                } else {
                    ptr::null_mut()
                },
                subtree_domain_map: if Self::IS_MULTI_DOMAIN {
                    payload.add(layout.domain_map).cast()
                } else {
                    ptr::null_mut()
                },
                domain_first_subtree: if Self::IS_MULTI_DOMAIN {
                    payload
                        .add(layout.domain_map)
                        .cast::<u16>()
                        .add(num_subtrees as usize)
                } else {
                    ptr::null_mut()
                },
            }
        };

        // SAFETY: as above, and nobody else sees the payload yet.
        unsafe {
            if !Self::IS_SINGLE_SUBTREE {
                for subtree_index in 0..num_subtrees as usize {
                    nodes
                        .subtrees
                        .add(subtree_index)
                        .write(Subtree::new(Self::ALL_LEAVES_MASK));
                }
            }

            // Every entry and every leaf is free.
            for leaf_index in 0..num_leaves as usize {
                nodes
                    .leaves
                    .add(leaf_index)
                    .write(CacheLine(LeafMasks::new(Self::ALL_JOBLETS_MASK)));
            }

            for entry_index in 0..num_entries as usize {
                nodes
                    .entries
                    .add(entry_index)
                    .write(Slot::new(ptr::null_mut()));
            }

            let mut first_subtree_index = 0;

            for domain_index in 0..num_domains {
                let domain_size = domain_sizes.domain_size(num_subtrees, domain_index);

                nodes
                    .domain_first_subtree
                    .add(domain_index as usize)
                    .write(first_subtree_index as u16);

                for local_index in 0..domain_size {
                    nodes
                        .subtree_domain_map
                        .add((first_subtree_index + local_index) as usize)
                        .write(((domain_index << DOMAIN_MAP_SHIFT) | local_index) as u16);
                }

                // One free bit per subtree that this domain has.
                Self::domain_at(nodes.domains, domain_index)
                    .write(ParentMasks::new(low_bits_mask(domain_size)));

                first_subtree_index += domain_size;
            }
        }

        let num_children = if Self::IS_MULTI_DOMAIN {
            num_domains
        } else {
            num_subtrees
        };

        // The root gets one free bit per child that it has, so that the scans of the borrows stay in bounds.
        Self {
            root: RootStorage::with_free(low_bits_mask(num_children), Self::ALL_LEAVES_MASK),
            nodes: CacheLine(nodes),
            num_registered_threads: CacheLine(AtomicU32::new(0)),
            _settings: PhantomData,
        }
    }

    /// Returns the address of a domain, with a shift because the stride is a power of 2.
    #[inline(always)]
    const fn domain_at(domains: *mut u8, domain_index: u32) -> *mut ParentMasks<N> {
        domains
            .wrapping_add((domain_index as usize) << Self::DOMAIN_STRIDE_SHIFT)
            .cast()
    }

    /// Returns the number of subtrees.
    #[inline]
    pub fn num_subtrees(&self) -> u32 {
        self.nodes.num_subtrees
    }

    /// Returns the number of joblets that the tree holds before it spills.
    #[inline]
    pub fn capacity(&self) -> u32 {
        self.nodes.num_entries
    }

    #[inline(always)]
    pub(crate) fn num_registered_threads(&self) -> &AtomicU32 {
        &self.num_registered_threads
    }

    /// Returns the masks of the root. A tree of one subtree has none.
    #[inline(always)]
    fn root(&self) -> &ParentMasks<N> {
        self.root.masks()
    }

    /// Returns a subtree. In a tree of one, it is at a fixed offset, which saves the load of a pointer.
    #[inline(always)]
    fn subtree(&self, subtree_index: u32) -> &Subtree<N> {
        joblet_assert!(
            subtree_index < self.nodes.num_subtrees,
            "subtree_index out of range"
        );

        if Self::IS_SINGLE_SUBTREE {
            self.root.subtree()
        } else {
            // SAFETY: the index is in range, see the module.
            unsafe { &*self.nodes.subtrees.add(subtree_index as usize) }
        }
    }

    #[inline(always)]
    fn leaf(&self, leaf_index: u32) -> &Leaf<N> {
        joblet_assert!(
            leaf_index < self.nodes.num_leaves,
            "leaf_index out of range"
        );

        // SAFETY: the index is in range, see the module.
        unsafe { &*self.nodes.leaves.add(leaf_index as usize) }
    }

    /// Returns the address of an entry. The caller owns the entry, or only does arithmetic with the address.
    #[inline(always)]
    fn entry(&self, entry_index: u32) -> *const Slot<*mut Joblet> {
        joblet_assert!(
            entry_index < self.nodes.num_entries,
            "entry_index out of range"
        );

        // SAFETY: the index is in range, see the module.
        unsafe { self.nodes.entries.add(entry_index as usize) }
    }

    /// Reads the joblet of an entry that the caller owns.
    #[inline(always)]
    fn read_entry(&self, entry_index: u32) -> *mut Joblet {
        // SAFETY: the address is valid, and an entry has one owner.
        unsafe { (*self.entry(entry_index)).get() }
    }

    /// Stores a joblet into an entry that the caller owns.
    #[inline(always)]
    fn write_entry(&self, entry_index: u32, joblet: *mut Joblet) {
        // SAFETY: the address is valid, and an entry has one owner.
        unsafe { (*self.entry(entry_index)).set(joblet) };
    }

    #[inline(always)]
    fn domain(&self, domain_index: u32) -> &ParentMasks<N> {
        joblet_assert!(
            domain_index < self.nodes.num_domains,
            "domain_index out of range"
        );

        // SAFETY: the index is in range, see the module.
        unsafe { &*Self::domain_at(self.nodes.domains, domain_index) }
    }

    /// Returns the entry of a subtree in the domain map. The path of a removal from the home subtree does not need it.
    #[inline(always)]
    fn domain_map_of(&self, subtree_index: u32) -> u32 {
        joblet_assert!(
            subtree_index < self.nodes.num_subtrees,
            "subtree_index out of range"
        );

        // SAFETY: the index is in range, see the module, and the map never changes.
        unsafe { u32::from(*self.nodes.subtree_domain_map.add(subtree_index as usize)) }
    }

    /// Returns the domain of a subtree.
    #[inline(always)]
    fn domain_of(&self, subtree_index: u32) -> u32 {
        self.domain_map_of(subtree_index) >> DOMAIN_MAP_SHIFT
    }

    /// Returns the place of a subtree in its domain.
    #[inline(always)]
    fn local_of(&self, subtree_index: u32) -> u32 {
        self.domain_map_of(subtree_index) & DOMAIN_LOCAL_MASK
    }

    /// Returns the index of the first subtree of a domain.
    #[inline(always)]
    fn first_subtree_of(&self, domain_index: u32) -> u32 {
        joblet_assert!(
            domain_index < self.nodes.num_domains,
            "domain_index out of range"
        );

        // SAFETY: the index is in range, see the module, and the table never changes.
        unsafe { u32::from(*self.nodes.domain_first_subtree.add(domain_index as usize)) }
    }

    /// Returns a snapshot of the work and the free entries. Flush the contexts of every thread first.
    pub fn stats(&self) -> TreeStats<N> {
        let mut stats = TreeStats {
            num_subtrees: self.nodes.num_subtrees,
            ..TreeStats::default()
        };

        for leaf_index in 0..self.nodes.num_leaves {
            let leaf = self.leaf(leaf_index);

            for (priority, num_joblets) in (0..).zip(&mut stats.num_joblets) {
                *num_joblets += leaf.pending_work(priority).load(Relaxed).count_ones();
            }

            stats.num_free_entries += leaf.free_joblets.load(Relaxed).count_ones();
        }

        // Count the spilled joblets from the counters: only the holder of the claim may walk the lists, because another
        // thread can pop a joblet and destroy it at any time.
        for subtree_index in 0..self.nodes.num_subtrees {
            let subtree = self.subtree(subtree_index);

            for (priority, num_joblets) in (0..).zip(&mut stats.num_joblets) {
                let num_spilled = subtree.num_spilled(priority).load(Relaxed);

                *num_joblets += num_spilled;
                stats.num_spilled_joblets += num_spilled;
            }

            #[cfg(feature = "eviction_stats")]
            {
                stats.num_evictions += subtree.spill.num_evictions.load(Relaxed);
            }
        }

        stats.num_total_joblets = stats.num_joblets.iter().sum();
        stats
    }

    /// Returns the counts of the work mask writes above the leaves. Read them while no thread uses the tree.
    #[cfg(feature = "cascade_stats")]
    pub fn cascade_stats(&self) -> CascadeStats {
        let mut stats = CascadeStats::default();

        for subtree_index in 0..self.nodes.num_subtrees {
            let cascades = &self.subtree(subtree_index).cascades;

            stats.num_publish_to_subtree += cascades.num_publish_to_subtree.load(Relaxed);
            stats.num_publish_to_root += cascades.num_publish_to_root.load(Relaxed);
            stats.num_clear_to_subtree += cascades.num_clear_to_subtree.load(Relaxed);
            stats.num_clear_to_root += cascades.num_clear_to_root.load(Relaxed);
        }

        stats
    }

    /// Resets the counts of [`cascade_stats`](Self::cascade_stats). Call it while no thread uses the tree, too.
    #[cfg(feature = "cascade_stats")]
    pub fn reset_cascade_stats(&self) {
        for subtree_index in 0..self.nodes.num_subtrees {
            let cascades = &self.subtree(subtree_index).cascades;

            cascades.num_publish_to_subtree.store(0, Relaxed);
            cascades.num_publish_to_root.store(0, Relaxed);
            cascades.num_clear_to_subtree.store(0, Relaxed);
            cascades.num_clear_to_root.store(0, Relaxed);
        }
    }

    /// Panics if the tree still holds joblets, or if a leaked context still holds entries.
    ///
    /// Parent masks may hold stale bits, so this looks at the leaves and at the spill counts: a deferred clear leaves
    /// the parent bits of an empty leaf set, and a drain may leave the bits of the spilled masks. A bit of a leaf is
    /// only set while a joblet has its entry.
    fn assert_drained(&self) {
        let stats = self.stats();

        assert!(
            stats.num_total_joblets == 0,
            "a joblet is still in the tree, remove it before the tree is dropped"
        );
        assert!(
            stats.num_free_entries == self.capacity(),
            "a context that was never dropped still holds free entries"
        );

        for subtree_index in 0..self.nodes.num_subtrees {
            let subtree = self.subtree(subtree_index);

            assert!(
                subtree.free_leaves().load(Relaxed) == Self::ALL_LEAVES_MASK,
                "a leaf with free entries is hidden"
            );

            for priority in 0..N as u32 {
                assert!(
                    subtree.spill.head(priority).load(Relaxed).is_null(),
                    "a spill stack is not empty"
                );

                // SAFETY: the tree is being dropped, so no other thread uses it.
                let (head, tail) = unsafe {
                    (
                        subtree.spill.drain_head(priority).get(),
                        subtree.spill.drain_tail(priority).get(),
                    )
                };
                assert!(
                    head.is_null() && tail.is_null(),
                    "a drain list is not empty"
                );
            }
        }
    }
}

impl<const N: usize, S: TreeSettings<Topology = MultiDomain>> Tree<N, S> {
    /// Creates a tree with one domain per element of `domain_sizes`, with that many subtrees each.
    ///
    /// The subtrees of a domain have consecutive indices, so that you can map the domains to core complexes, NUMA nodes
    /// or core clusters. Returns `None` when there are no domains or more than 64, when the size of one is not in
    /// `1..=64`, and when the allocation fails.
    #[cfg(feature = "alloc")]
    pub fn with_domains(domain_sizes: &[u32]) -> Option<Self> {
        Self::allocate(
            count_domain_subtrees(domain_sizes),
            DomainSizes::Explicit(domain_sizes),
        )
    }

    /// Creates a tree like [`with_domains`](Self::with_domains), in a buffer of yours like [`new_in`](Self::new_in).
    pub fn with_domains_in<'buffer>(
        buffer: &'buffer mut [MaybeUninit<u8>],
        domain_sizes: &[u32],
    ) -> Option<TreeInPlace<'buffer, N, S>> {
        Self::build_in(
            buffer,
            count_domain_subtrees(domain_sizes),
            DomainSizes::Explicit(domain_sizes),
        )
    }

    /// Returns the size of the buffer that [`with_domains_in`](Self::with_domains_in) needs.
    ///
    /// # Panics
    /// If the domains are not valid.
    pub const fn size_with_domains_in(domain_sizes: &[u32]) -> usize {
        const { Self::VALIDATE };

        let num_subtrees = count_domain_subtrees(domain_sizes);
        assert!(
            num_subtrees != 0,
            "a tree has 1 to 64 domains of 1 to 64 subtrees"
        );

        size_of::<Self>() + Self::payload_layout(domain_sizes.len() as u32, num_subtrees).size
    }

    /// Returns the number of domains.
    pub fn num_domains(&self) -> u32 {
        self.nodes.num_domains
    }

    /// Returns the number of subtrees of a domain.
    ///
    /// # Panics
    /// If there is no such domain.
    pub fn domain_size(&self, domain_index: u32) -> u32 {
        assert!(
            domain_index < self.nodes.num_domains,
            "domain_index out of range"
        );

        let end_subtree_index = if domain_index + 1 < self.nodes.num_domains {
            self.first_subtree_of(domain_index + 1)
        } else {
            self.nodes.num_subtrees
        };

        end_subtree_index - self.first_subtree_of(domain_index)
    }

    /// Returns the index of a subtree from its domain and its place in that domain.
    ///
    /// # Panics
    /// If there is no such domain, or no such subtree in it.
    pub fn subtree_index_of(&self, domain_index: u32, local_index: u32) -> u32 {
        assert!(
            local_index < self.domain_size(domain_index),
            "local_index out of range"
        );

        self.first_subtree_of(domain_index) + local_index
    }

    /// Returns the domain of a subtree.
    ///
    /// # Panics
    /// If there is no such subtree.
    pub fn domain_index_of(&self, subtree_index: u32) -> u32 {
        assert!(
            subtree_index < self.nodes.num_subtrees,
            "subtree_index out of range"
        );

        self.domain_of(subtree_index)
    }
}

impl<const N: usize, S: TreeSettings> Drop for Tree<N, S> {
    fn drop(&mut self) {
        if HAS_ASSERT_CHECKS {
            self.assert_drained();
        }

        // The atomics of loom have to be dropped, the ones of the standard library do not.
        #[cfg(loom)]
        // SAFETY: `build` initialized these arrays, and nobody uses them any longer.
        unsafe {
            for domain_index in 0..self.nodes.num_domains {
                ptr::drop_in_place(Self::domain_at(self.nodes.domains, domain_index));
            }
            if !Self::IS_SINGLE_SUBTREE {
                ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                    self.nodes.subtrees,
                    self.nodes.num_subtrees as usize,
                ));
            }
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.nodes.leaves,
                self.nodes.num_leaves as usize,
            ));
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.nodes.entries,
                self.nodes.num_entries as usize,
            ));
        }

        #[cfg(feature = "alloc")]
        if self.nodes.owns_payload {
            // The payload starts with its first array, which depends on the topology.
            let payload = if Self::IS_MULTI_DOMAIN {
                self.nodes.domains
            } else if Self::IS_SINGLE_SUBTREE {
                self.nodes.leaves.cast()
            } else {
                self.nodes.subtrees.cast()
            };

            // SAFETY: `allocate` got the payload from the global allocator with this layout.
            unsafe {
                alloc::alloc::dealloc(
                    payload,
                    Self::allocation_layout(self.nodes.num_domains, self.nodes.num_subtrees),
                );
            }
        }
    }
}

impl<const N: usize, S: TreeSettings> core::fmt::Debug for Tree<N, S> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Tree")
            .field("topology", &S::Topology::KIND)
            .field("num_subtrees", &self.nodes.num_subtrees)
            .field("num_domains", &self.nodes.num_domains)
            .field("capacity", &self.nodes.num_entries)
            .finish_non_exhaustive()
    }
}

/// A [`Tree`] in a buffer that it borrows, see [`Tree::new_in`].
pub struct TreeInPlace<'buffer, const N: usize, S: TreeSettings = DefaultSettings> {
    tree: NonNull<Tree<N, S>>,
    _buffer: PhantomData<(&'buffer mut [MaybeUninit<u8>], Tree<N, S>)>,
}

// SAFETY: this owns a tree, which is Send.
unsafe impl<const N: usize, S: TreeSettings> Send for TreeInPlace<'_, N, S> {}
// SAFETY: this only lends out a tree, which is Sync.
unsafe impl<const N: usize, S: TreeSettings> Sync for TreeInPlace<'_, N, S> {}

impl<const N: usize, S: TreeSettings> Deref for TreeInPlace<'_, N, S> {
    type Target = Tree<N, S>;

    #[inline]
    fn deref(&self) -> &Tree<N, S> {
        // SAFETY: `build_in` wrote the tree, and it lives until this is dropped.
        unsafe { self.tree.as_ref() }
    }
}

impl<const N: usize, S: TreeSettings> Drop for TreeInPlace<'_, N, S> {
    fn drop(&mut self) {
        // SAFETY: `build_in` wrote the tree, and nothing uses it after this.
        unsafe { self.tree.drop_in_place() };
    }
}

impl<const N: usize, S: TreeSettings> core::fmt::Debug for TreeInPlace<'_, N, S> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        (**self).fmt(formatter)
    }
}

/// Sets bits of a leaf mask that the caller owns, and returns the previous mask.
///
/// The bits are clear, so an addition sets them, without a carry. On x86-64 that is one `lock xadd`, while a `fetch_or`
/// whose result is used is a loop around `lock cmpxchg`. Never use this on a parent mask: its bits have no owner.
#[inline(always)]
fn fetch_set_owned_bits(mask: &AtomicU64, owned_bits: u64) -> u64 {
    let old_mask = mask.fetch_add(owned_bits, crate::sync::Release);

    joblet_assert!(
        old_mask & owned_bits == 0,
        "a bit that the caller owns cannot be set already"
    );

    old_mask
}
