// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

use core::fmt;
use core::ptr::NonNull;

use crate::joblet::{Handle, Joblet};
use crate::node::{CacheLine, ParentMasks, Subtree};
use crate::sync::AtomicU64;

/// The number of mask levels of a tree, see [`TreeSettings::Topology`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyKind {
    /// See [`SingleSubtree`].
    SingleSubtree,
    /// See [`SingleDomain`].
    SingleDomain,
    /// See [`MultiDomain`].
    MultiDomain,
}

impl TopologyKind {
    /// The maximum number of subtrees of a tree: 1, 64 or 4096.
    pub const fn max_subtrees(self) -> u32 {
        match self {
            Self::SingleSubtree => 1,
            Self::SingleDomain => 64,
            Self::MultiDomain => 4096,
        }
    }
}

mod sealed {
    use super::{AtomicU64, ParentMasks, Subtree};

    /// What a tree holds at its root: the masks above the subtrees, or the only subtree itself. The methods for the
    /// other kind of root are never reached.
    pub trait RootStorage<const N: usize> {
        #[doc(hidden)]
        fn with_free(free_children: u64, free_leaves: u64) -> Self;
        #[doc(hidden)]
        fn masks(&self) -> &ParentMasks<N>;
        #[doc(hidden)]
        fn subtree(&self) -> &Subtree<N>;
        /// The idle subtrees, or the idle domains, which every topology has.
        #[doc(hidden)]
        fn idle_children(&self) -> &AtomicU64;
    }

    pub trait Sealed {
        #[doc(hidden)]
        type Root<const N: usize>: RootStorage<N>;
    }
}

pub use sealed::RootStorage;

/// The root of a tree of one subtree: the subtree itself.
#[repr(C)]
pub struct SingleSubtreeRoot<const N: usize> {
    /// At a fixed offset in the tree, on its first line, so that adds and removals load no pointer to find it.
    subtree: Subtree<N>,
    idle: CacheLine<AtomicU64>,
}

impl<const N: usize> RootStorage<N> for SingleSubtreeRoot<N> {
    fn with_free(_free_children: u64, free_leaves: u64) -> Self {
        Self {
            subtree: Subtree::new(free_leaves),
            idle: CacheLine(AtomicU64::new(0)),
        }
    }

    #[inline(always)]
    #[expect(
        clippy::unreachable,
        reason = "the topology of the tree rules this call out"
    )]
    fn masks(&self) -> &ParentMasks<N> {
        unreachable!("a tree of one subtree has no root masks")
    }

    #[inline(always)]
    fn subtree(&self) -> &Subtree<N> {
        &self.subtree
    }

    #[inline(always)]
    fn idle_children(&self) -> &AtomicU64 {
        &self.idle
    }
}

impl<const N: usize> RootStorage<N> for ParentMasks<N> {
    fn with_free(free_children: u64, _free_leaves: u64) -> Self {
        Self::new(free_children)
    }

    #[inline(always)]
    fn masks(&self) -> &Self {
        self
    }

    #[inline(always)]
    #[expect(
        clippy::unreachable,
        reason = "the topology of the tree rules this call out"
    )]
    fn subtree(&self) -> &Subtree<N> {
        unreachable!("the subtrees are in the payload")
    }

    #[inline(always)]
    fn idle_children(&self) -> &AtomicU64 {
        self.idle()
    }
}

/// The mask levels of a tree: [`SingleSubtree`], [`SingleDomain`] or [`MultiDomain`].
pub trait Topology: sealed::Sealed + 'static {
    /// The value that matches this type.
    const KIND: TopologyKind;
}

/// Two levels (leaf, subtree): one subtree, inside the tree object, and no root masks.
///
/// This removes the masks above the subtree, the borrows and steals between subtrees, and the masks of the subtrees
/// with spilled joblets.
///
/// Fits the queue of one consumer, such as a render or an audio thread, and targets with few cores. Every context
/// binds to subtree 0, and masked removals ignore their steal mask.
#[derive(Clone, Copy, Debug)]
pub struct SingleSubtree;

/// Three levels (leaf, subtree, root): up to 64 subtrees. The default.
///
/// Each worker drains its own subtree first and steals from the others.
#[derive(Clone, Copy, Debug)]
pub struct SingleDomain;

/// Four levels (leaf, subtree, domain, top): up to 64 domains of up to 64 subtrees, 4096 in total.
///
/// Map the domains to core complexes, NUMA nodes or core clusters: the subtrees of a domain have consecutive
/// indices, and a removal steals within its own domain first. Steal masks and idle masks hold one bit per domain.
///
/// The cost is one more mask level for the publishes and the clears that reach the top, and for the steals from other
/// subtrees.
#[derive(Clone, Copy, Debug)]
pub struct MultiDomain;

impl sealed::Sealed for SingleSubtree {
    type Root<const N: usize> = SingleSubtreeRoot<N>;
}

impl Topology for SingleSubtree {
    const KIND: TopologyKind = TopologyKind::SingleSubtree;
}

impl sealed::Sealed for SingleDomain {
    type Root<const N: usize> = ParentMasks<N>;
}

impl Topology for SingleDomain {
    const KIND: TopologyKind = TopologyKind::SingleDomain;
}

impl sealed::Sealed for MultiDomain {
    type Root<const N: usize> = ParentMasks<N>;
}

impl Topology for MultiDomain {
    const KIND: TopologyKind = TopologyKind::MultiDomain;
}

pub type Root<const N: usize, S> = <<S as TreeSettings>::Topology as sealed::Sealed>::Root<N>;

mod sealed_idle {
    pub trait Sealed {
        #[doc(hidden)]
        fn add_result(load_idle_mask: impl FnOnce() -> u64) -> Self::AddResult
        where
            Self: super::IdleWakeMode;
    }
}

/// Whether adds report the idle subtrees: [`NoIdleWake`] or [`IdleWake`].
pub trait IdleWakeMode: sealed_idle::Sealed + 'static {
    /// True for [`IdleWake`].
    const IS_ENABLED: bool;

    /// What an add returns: nothing, or an [`IdleMask`].
    type AddResult;
}

/// Adds return nothing and do not look for idle workers. The default.
#[derive(Clone, Copy, Debug)]
pub struct NoIdleWake;

/// The tree tracks the subtrees with no awake worker, and every add returns them as an [`IdleMask`].
///
/// A worker that finds no work calls [`announce_idle`](crate::Tree::announce_idle), tries one last removal, and
/// sleeps only if that one misses and [`contains`](crate::Tree::contains) finds nothing. A producer that gets a mask
/// that is not 0 calls [`claim_idle_worker`](crate::Tree::claim_idle_worker) and wakes a sleeper of that subtree.
///
/// Every add ends on a full barrier after its publish, which on x86-64 costs one load: the locked publish is a full
/// barrier already. The fence that an event count outside the tree needs costs about 7ns there. An add that only spills
/// has no such publish at its end, and does pay for a fence.
///
/// The policy is one awake worker per subtree. A worker that takes work after `announce_idle` clears its bit with
/// [`cancel_idle`](crate::Tree::cancel_idle), and `claim_idle_worker` clears the bit for the worker to wake.
///
/// When an awake worker blocks outside the scheduler, hand its subtree over, so that the sleepers do not stall: wake
/// one of them, or bind another worker to that subtree. Pools that switch fibers or run other work during a wait never
/// leave their subtree.
#[derive(Clone, Copy, Debug)]
pub struct IdleWake;

impl sealed_idle::Sealed for NoIdleWake {
    #[inline(always)]
    fn add_result(_load_idle_mask: impl FnOnce() -> u64) {}
}

impl IdleWakeMode for NoIdleWake {
    const IS_ENABLED: bool = false;
    type AddResult = ();
}

impl sealed_idle::Sealed for IdleWake {
    #[inline(always)]
    fn add_result(load_idle_mask: impl FnOnce() -> u64) -> IdleMask {
        IdleMask(load_idle_mask())
    }
}

impl IdleWakeMode for IdleWake {
    const IS_ENABLED: bool = true;
    type AddResult = IdleMask;
}

/// The subtrees, or the domains of a [`MultiDomain`] tree, with no awake worker: one bit each.
///
/// It is a transparent wrapper of a `u64`, so an add returns it in a register and can end on a jump.
#[must_use = "wake an idle worker when the mask is not empty, see Tree::claim_idle_worker"]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct IdleMask(pub u64);

impl IdleMask {
    /// Returns true when every subtree has an awake worker.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Whether adds and removals check that their context is bound to the tree they are called on.
#[derive(Clone, Copy)]
pub struct ContextValidation(bool);

impl ContextValidation {
    /// Every call compares the tree of its context with the tree it runs on, and panics when they differ, before the
    /// call can corrupt either tree or hide the bug.
    pub const CHECKED: Self = Self(true);

    /// Leaves the check to debug builds.
    ///
    /// # Safety
    /// No safe code protects a tree with this setting: every context handed to one of its methods must be bound to
    /// that same tree.
    pub const unsafe fn unchecked() -> Self {
        Self(false)
    }

    pub(crate) const fn is_checked(self) -> bool {
        self.0
    }
}

impl fmt::Debug for ContextValidation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(if self.0 {
            "ContextValidation::CHECKED"
        } else {
            "ContextValidation::unchecked()"
        })
    }
}

/// The instructions that the hot functions of a tree may use on top of those that the whole program is compiled for.
///
/// This is for a program that runs on the baseline of its architecture and picks a faster tree when the processor
/// allows it, which the crate `joblet_dispatch` does. A program compiled for the higher level needs nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstructionSet(InstructionSetKind);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InstructionSetKind {
    Compiled,
    X86_64V3,
    Aarch64LseRcpc,
}

impl InstructionSet {
    /// The instructions that the program is compiled for.
    pub const COMPILED: Self = Self(InstructionSetKind::Compiled);

    /// The AVX2, BMI1, BMI2, LZCNT and POPCNT instructions of x86-64-v3. The same as [`Self::COMPILED`] on another
    /// architecture.
    ///
    /// # Safety
    /// The processor that runs a tree with this setting must have all of them.
    pub const unsafe fn x86_64_v3() -> Self {
        Self(InstructionSetKind::X86_64V3)
    }

    /// The LSE atomics of `ARMv8.1` and the `RCpc` loads of `ARMv8.3`. The same as [`Self::COMPILED`] on another
    /// architecture.
    ///
    /// Set [`RELAXED_PRIORITY_WALK`](TreeSettings::RELAXED_PRIORITY_WALK) to false along with it.
    ///
    /// # Safety
    /// The processor that runs a tree with this setting must have both.
    pub const unsafe fn aarch64_lse_rcpc() -> Self {
        Self(InstructionSetKind::Aarch64LseRcpc)
    }

    /// Without SSE2, on a kernel target, a function cannot turn AVX2 on.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    pub(crate) const fn is_x86_64_v3(self) -> bool {
        matches!(self.0, InstructionSetKind::X86_64V3)
    }

    #[cfg(target_arch = "aarch64")]
    pub(crate) const fn is_aarch64_lse_rcpc(self) -> bool {
        matches!(self.0, InstructionSetKind::Aarch64LseRcpc)
    }
}

/// The compile-time options of a [`Tree`](crate::Tree) and of its contexts.
///
/// Declare a type with [`tree_settings!`](crate::tree_settings), which fills in the defaults. The measurements quoted
/// here come from the C++ library.
///
/// The settings are part of the type of a tree, so one program can have trees with different settings, and the context
/// of one type of tree does not fit another. Some defaults depend on the target that the program is compiled for.
pub trait TreeSettings: 'static {
    /// The mask levels and the maximum number of subtrees: [`SingleSubtree`], [`SingleDomain`] or [`MultiDomain`].
    type Topology: Topology;

    /// What adds take and removals return: `NonNull<Joblet>`, or [`JobletPtr`](crate::JobletPtr) to attach a tag of
    /// three bits to every joblet.
    ///
    /// The tag lets a caller carry a small kind of work without a field in each joblet. It rides in the low bits of the
    /// address, and in the state word of the joblet while it is spilled, so the tree needs no extra storage. Removals
    /// of resident joblets cost the same with it. The spill lists pay a mask and a compare per link.
    type Handle: Handle;

    /// Whether adds report the idle subtrees: [`NoIdleWake`] or [`IdleWake`].
    type IdleWake: IdleWakeMode;

    /// Collects the entries released outside the add cache of a context in a second cache, which follows a drain from
    /// leaf to leaf and returns a whole leaf at once.
    ///
    /// When false, a removal caches its entry only if it is in the leaf of the add cache, and returns any other one by
    /// one. The add cache and the rules about flushes stay the same.
    ///
    /// This reduces the contention of drains. On Zen+, removals are 14% to 25% faster at every priority. On M1,
    /// traversals of stencil graphs are 24% to 31% faster at four and eight threads.
    ///
    /// Turn it off for mixed priorities under load, which lose about 4% because stolen entries miss the add cache, or
    /// when four contexts or more share a subtree, which run 1.04x to 1.47x slower on M1.
    const FREE_ENTRY_RELEASE_CACHE: bool = true;

    /// Tracks the cached leaves by pointer alone rather than with their index. Faster on `AArch64`, slower on x86-64.
    ///
    /// When true, the release cache keeps only the pointer to its leaf, and an add publishes through the pointer to the
    /// cached leaf. When false, the release cache keeps the index too, and an add finds the leaf from its index. That
    /// holds without a release cache as well.
    ///
    /// On M1, true saves 9 instructions per drain and 2 per add. On Zen+, false is about 13% faster for pairs of an add
    /// and a removal, because the locked publish holds back retirement until the store queue drains.
    const FREE_ENTRY_CACHE_BY_POINTER: bool = cfg!(target_arch = "aarch64");

    /// Leaves the parent work bit set when a removal empties the leaf that the context adds to, so that the next add
    /// does not have to set it again, nor write to the root.
    ///
    /// The clear is not deferred while the subtree has work of a lower priority. When false, every removal that empties
    /// a leaf clears the parent masks right away.
    ///
    /// On M1 at eight threads, draining a populated tree drops from 89.9ns to 2.88ns per operation, and stencil graphs
    /// run 31% to 36% faster. Pairs of a removal and an add run 10% faster.
    ///
    /// Turn it off for workers that poll an almost empty tree and never park: they keep hitting the stale bit, which
    /// raises the latency of a chain of tasks by 30% to 2.4x. Parking after 32 misses removes that regression.
    const DEFER_CACHED_LEAF_CLEAR: bool = true;

    /// Compiles the common removal as a function without a stack frame that jumps to its cold paths.
    ///
    /// When false, the drain stays in one function, with a stack frame for the paths of a miss.
    ///
    /// On Zen+, local removals are 5.7% to 13.2% faster, and pairs of a removal and an add 5.3% to 8.0%. On M1, nine of
    /// ten shapes of payloads are 0.1% to 4% faster, while short chains of multiplications through a stack slot are
    /// about 9% slower, because they overlap differently out of order. Turn it off only when that shape dominates.
    const SPLIT_DRAIN: bool = true;

    /// Walks the priorities with relaxed loads, and one acquire fence before the drain.
    ///
    /// When false, every load of a mask in the walk is an acquire. The removal of a joblet of the last of four
    /// priorities reads seven masks, so the cost of these loads shows:
    ///
    /// * With `RCpc` (`ldapr`), acquire loads are cheap, and the relaxed walk costs 0.9% to 4.0% on mixed workloads on
    ///   M1 with 5 to 8 threads.
    /// * Without it (`ldar`), acquire loads stall behind older release stores. On A10X, the relaxed walk brings
    ///   removals from 37.9ns-88.5ns down to 30.6ns-30.9ns across the priorities.
    /// * On x86-64, both compile to the same code.
    const RELAXED_PRIORITY_WALK: bool =
        cfg!(all(target_arch = "aarch64", not(target_feature = "rcpc")));

    /// Whether every call checks that its context is bound to the tree. Turn it off only if the callers guarantee it.
    const CONTEXT_VALIDATION: ContextValidation = ContextValidation::CHECKED;

    /// The instructions of the hot functions, for a program that picks its tree at run time.
    const INSTRUCTION_SET: InstructionSet = InstructionSet::COMPILED;

    /// One boost in this many looks at the spill lists of a priority before its resident joblets. At least 1, for
    /// always.
    ///
    /// Both share one budget per priority, and the second gets what the first leaves of it. If the resident joblets
    /// always went first, a full tree that keeps seating joblets could starve its spill lists. On Zen+, a period of 4
    /// reaches 90% of the joblets that overflowed in 600ms, against 63% for a period of 2, and still moves a spilled
    /// backlog forward.
    const BOOST_SPILLED_FIRST_PERIOD: u32 = 4;

    /// One removal in this many, per context, serves a lower priority that waits. 0 keeps strict priority order.
    ///
    /// Such a removal never skips priority 0, so a tree needs three priorities or more to use it. While priority 0 has
    /// work, every call stays strict. A context can change its own period with
    /// [`set_starved_removal_period`](crate::ThreadContext::set_starved_removal_period).
    ///
    /// The turn rotates among the lower priorities, and looks at both the resident and the spilled joblets. If it finds
    /// nothing, an ordinary removal follows. This needs no heartbeat thread. It adds one decrement and one branch to
    /// every removal, on a line that belongs to the context.
    const STARVED_REMOVAL_PERIOD: u32 = 0;

    /// The number of leaves of a subtree: a power of 2 from 1 to 64.
    ///
    /// A subtree holds this many leaves times [`NUM_JOBLETS_PER_LEAF_NODE`](Self::NUM_JOBLETS_PER_LEAF_NODE) joblets
    /// before it borrows, evicts or spills: 4096 by default. A smaller value takes less memory per subtree and stays in
    /// the L2 cache more easily, but these come earlier. Threads never steal in bulk from subtrees of fewer than 8
    /// leaves.
    const NUM_LEAF_NODES_PER_SUBTREE: u32 = 64;

    /// The number of entries of a leaf: a power of 2 from 1 to 64.
    ///
    /// Smaller values let tests and model checks reach full leaves, borrows, evictions and spills with few joblets.
    /// Threads never steal in bulk from leaves of fewer than 8 entries.
    const NUM_JOBLETS_PER_LEAF_NODE: u32 = 64;
}

/// The default [`TreeSettings`].
#[derive(Clone, Copy, Debug)]
pub struct DefaultSettings;

impl TreeSettings for DefaultSettings {
    type Topology = SingleDomain;
    type Handle = NonNull<Joblet>;
    type IdleWake = NoIdleWake;
}
