// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The functions of the four kinds of trees, behind pointers without their types.

use core::ptr::NonNull;

use joblet::{
    BoostContext, ContextValidation, InstructionSet, Joblet, MultiDomain, NoIdleWake, SingleDomain,
    ThreadContext, Topology, Tree, TreeSettings,
};

use crate::{Build, Layout, NUM_PRIORITIES, TreeStats};

/// A tree, a thread context or a boost context. The table that made it knows which type it is.
pub type Erased = NonNull<()>;

type Handle = NonNull<Joblet>;

/// The functions of one kind of tree: one build with one topology.
///
/// # Safety
/// Every pointer that goes to a function must come from the `new_*` function of the same table, with nothing else that
/// uses a context at the same time, and a context only goes along with the tree that it was made for. The processor has
/// the features of the build of the table.
pub struct Table {
    /// Creates a tree. Returns `None` for a layout of the other topology too.
    pub new_tree: unsafe fn(Layout<'_>) -> Option<Erased>,
    /// Destroys a tree of `new_tree`.
    pub drop_tree: unsafe fn(Erased),
    /// Returns true if the tree has work at a priority of the mask.
    pub contains: unsafe fn(Erased, u32) -> bool,
    /// Returns true if the tree has no work.
    pub is_empty: unsafe fn(Erased) -> bool,
    /// Returns true if the tree has more important work than the priority.
    pub contains_below: unsafe fn(Erased, u32) -> bool,
    /// Counts the joblets and the free entries of a tree.
    pub stats: unsafe fn(Erased) -> TreeStats,

    /// Binds a thread context to a subtree of the tree, the next one round robin for `None`.
    pub new_thread_context: unsafe fn(Erased, Option<u32>) -> Erased,
    /// Destroys a context of `new_thread_context`, which flushes it.
    pub drop_thread_context: unsafe fn(Erased),
    /// Returns the home subtree of a thread context.
    pub subtree_index: unsafe fn(Erased) -> u32,
    /// Returns the free entries that a thread context holds to its tree.
    pub flush: unsafe fn(Erased),
    /// Binds a boost context to the tree.
    pub new_boost_context: unsafe fn(Erased) -> Erased,
    /// Destroys a context of `new_boost_context`.
    pub drop_boost_context: unsafe fn(Erased),

    /// Adds a joblet at a priority. This and the functions below take the tree and then the context.
    pub add: unsafe fn(Erased, Erased, Handle, u32),
    /// Adds a run of joblets at one priority.
    pub add_batch: unsafe fn(Erased, Erased, &[Handle], u32),
    /// Removes one of the most important joblets.
    pub try_remove: unsafe fn(Erased, Erased) -> Option<Handle>,
    /// Removes a joblet that matches a priority mask and a steal mask.
    pub try_remove_masked: unsafe fn(Erased, Erased, u32, u64) -> Option<Handle>,
    /// The last masked removal of a worker before it parks.
    pub try_remove_final: unsafe fn(Erased, Erased, u32, u64) -> Option<Handle>,
    /// Raises joblets by one priority, up to this many per priority. Takes a boost context.
    pub boost_n: unsafe fn(Erased, Erased, u32) -> u32,
}

/// The settings of a build. The wrappers check that a context belongs to the tree, so the tree does not.
macro_rules! build_settings {
    ($name:ident, $topology:ty, $instruction_set:expr $(, $relaxed_walk:literal)?) => {
        joblet::tree_settings! {
            struct $name {
                type Topology = $topology;
                const INSTRUCTION_SET: InstructionSet = $instruction_set;
                // SAFETY: the functions of a table require it of their caller.
                const CONTEXT_VALIDATION: ContextValidation = unsafe { ContextValidation::unchecked() };
                $(const RELAXED_PRIORITY_WALK: bool = $relaxed_walk;)?
            }
        }
    };
}

/// Makes the trees that a topology allows.
trait DispatchTopology: Topology + Sized {
    fn new_tree<S: TreeSettings<Topology = Self>>(
        layout: Layout<'_>,
    ) -> Option<Tree<NUM_PRIORITIES, S>>;
}

impl DispatchTopology for SingleDomain {
    fn new_tree<S: TreeSettings<Topology = Self>>(
        layout: Layout<'_>,
    ) -> Option<Tree<NUM_PRIORITIES, S>> {
        match layout {
            Layout::SingleDomain(num_subtrees) => Tree::new(num_subtrees),
            Layout::MultiDomain(_) | Layout::Domains(_) => None,
        }
    }
}

impl DispatchTopology for MultiDomain {
    fn new_tree<S: TreeSettings<Topology = Self>>(
        layout: Layout<'_>,
    ) -> Option<Tree<NUM_PRIORITIES, S>> {
        match layout {
            Layout::SingleDomain(_) => None,
            Layout::MultiDomain(num_subtrees) => Tree::new(num_subtrees),
            Layout::Domains(domain_sizes) => Tree::with_domains(domain_sizes),
        }
    }
}

/// Declares the functions of a build, which is a module, with the attributes that give them its instructions.
macro_rules! build_functions {
    ($name:ident $(, #[$features:meta])?) => {
        mod $name {
            #![expect(
                clippy::undocumented_unsafe_blocks,
                reason = "all the functions rest on the safety section of `Table`: the pointers are of these types"
            )]

            use super::*;

            type TreeOf<S> = Tree<NUM_PRIORITIES, S>;
            type ThreadContextOf<S> = ThreadContext<'static, NUM_PRIORITIES, S>;
            type BoostContextOf<S> = BoostContext<'static, NUM_PRIORITIES, S>;

            unsafe fn new_tree<S: TreeSettings<Topology: DispatchTopology>>(layout: Layout<'_>) -> Option<Erased> {
                let tree = Box::new(S::Topology::new_tree::<S>(layout)?);
                Some(NonNull::from(Box::leak(tree)).cast())
            }

            unsafe fn drop_tree<S: TreeSettings>(tree: Erased) {
                drop(unsafe { Box::from_raw(tree.cast::<TreeOf<S>>().as_ptr()) });
            }

            unsafe fn contains<S: TreeSettings>(tree: Erased, priority_mask: u32) -> bool {
                unsafe { tree.cast::<TreeOf<S>>().as_ref() }.contains(priority_mask)
            }

            unsafe fn is_empty<S: TreeSettings>(tree: Erased) -> bool {
                unsafe { tree.cast::<TreeOf<S>>().as_ref() }.is_empty()
            }

            unsafe fn contains_below<S: TreeSettings>(tree: Erased, priority: u32) -> bool {
                unsafe { tree.cast::<TreeOf<S>>().as_ref() }.contains_below(priority)
            }

            unsafe fn stats<S: TreeSettings>(tree: Erased) -> TreeStats {
                unsafe { tree.cast::<TreeOf<S>>().as_ref() }.stats()
            }

            unsafe fn new_thread_context<S: TreeSettings>(tree: Erased, subtree_index: Option<u32>) -> Erased {
                let tree: &'static TreeOf<S> = unsafe { tree.cast().as_ref() };
                let context: ThreadContextOf<S> = subtree_index.map_or_else(
                    || ThreadContext::new(tree),
                    |subtree_index| ThreadContext::with_subtree(tree, subtree_index),
                );
                NonNull::from(Box::leak(Box::new(context))).cast()
            }

            unsafe fn drop_thread_context<S: TreeSettings>(context: Erased) {
                drop(unsafe { Box::from_raw(context.cast::<ThreadContextOf<S>>().as_ptr()) });
            }

            const unsafe fn subtree_index<S: TreeSettings>(context: Erased) -> u32 {
                unsafe { context.cast::<ThreadContextOf<S>>().as_ref() }.subtree_index()
            }

            unsafe fn flush<S: TreeSettings>(context: Erased) {
                unsafe { context.cast::<ThreadContextOf<S>>().as_mut() }.flush();
            }

            unsafe fn new_boost_context<S: TreeSettings>(tree: Erased) -> Erased {
                let tree: &'static TreeOf<S> = unsafe { tree.cast().as_ref() };
                let context: BoostContextOf<S> = BoostContext::new(tree);
                NonNull::from(Box::leak(Box::new(context))).cast()
            }

            unsafe fn drop_boost_context<S: TreeSettings>(context: Erased) {
                drop(unsafe { Box::from_raw(context.cast::<BoostContextOf<S>>().as_ptr()) });
            }

            $(#[$features])?
            unsafe fn add<S: TreeSettings<Handle = Handle, IdleWake = NoIdleWake>>(
                tree: Erased,
                context: Erased,
                joblet: Handle,
                priority: u32,
            ) {
                unsafe {
                    tree.cast::<TreeOf<S>>().as_ref().add(
                        context.cast::<ThreadContextOf<S>>().as_mut(),
                        joblet,
                        priority,
                    );
                }
            }

            $(#[$features])?
            unsafe fn add_batch<S: TreeSettings<Handle = Handle, IdleWake = NoIdleWake>>(
                tree: Erased,
                context: Erased,
                joblets: &[Handle],
                priority: u32,
            ) {
                unsafe {
                    tree.cast::<TreeOf<S>>().as_ref().add_batch(
                        context.cast::<ThreadContextOf<S>>().as_mut(),
                        joblets,
                        priority,
                    );
                }
            }

            $(#[$features])?
            unsafe fn try_remove<S: TreeSettings<Handle = Handle>>(
                tree: Erased,
                context: Erased,
            ) -> Option<Handle> {
                unsafe {
                    tree.cast::<TreeOf<S>>()
                        .as_ref()
                        .try_remove(context.cast::<ThreadContextOf<S>>().as_mut())
                }
            }

            $(#[$features])?
            unsafe fn try_remove_masked<S: TreeSettings<Handle = Handle>>(
                tree: Erased,
                context: Erased,
                priority_mask: u32,
                steal_mask: u64,
            ) -> Option<Handle> {
                unsafe {
                    tree.cast::<TreeOf<S>>().as_ref().try_remove_masked(
                        context.cast::<ThreadContextOf<S>>().as_mut(),
                        priority_mask,
                        steal_mask,
                    )
                }
            }

            $(#[$features])?
            unsafe fn try_remove_final<S: TreeSettings<Handle = Handle>>(
                tree: Erased,
                context: Erased,
                priority_mask: u32,
                steal_mask: u64,
            ) -> Option<Handle> {
                unsafe {
                    tree.cast::<TreeOf<S>>().as_ref().try_remove_final(
                        context.cast::<ThreadContextOf<S>>().as_mut(),
                        priority_mask,
                        steal_mask,
                    )
                }
            }

            $(#[$features])?
            unsafe fn boost_n<S: TreeSettings>(tree: Erased, context: Erased, num_joblets: u32) -> u32 {
                unsafe {
                    tree.cast::<TreeOf<S>>()
                        .as_ref()
                        .boost_n(context.cast::<BoostContextOf<S>>().as_mut(), num_joblets)
                }
            }

            pub(super) const fn table<S>() -> Table
            where
                S: TreeSettings<Topology: DispatchTopology, Handle = Handle, IdleWake = NoIdleWake>,
            {
                Table {
                    new_tree: new_tree::<S>,
                    drop_tree: drop_tree::<S>,
                    contains: contains::<S>,
                    is_empty: is_empty::<S>,
                    contains_below: contains_below::<S>,
                    stats: stats::<S>,
                    new_thread_context: new_thread_context::<S>,
                    drop_thread_context: drop_thread_context::<S>,
                    subtree_index: subtree_index::<S>,
                    flush: flush::<S>,
                    new_boost_context: new_boost_context::<S>,
                    drop_boost_context: drop_boost_context::<S>,
                    add: add::<S>,
                    add_batch: add_batch::<S>,
                    try_remove: try_remove::<S>,
                    try_remove_masked: try_remove_masked::<S>,
                    try_remove_final: try_remove_final::<S>,
                    boost_n: boost_n::<S>,
                }
            }
        }
    };
}

build_settings!(PortableSingleDomain, SingleDomain, InstructionSet::COMPILED);
build_settings!(PortableMultiDomain, MultiDomain, InstructionSet::COMPILED);
build_functions!(portable);

static PORTABLE_SINGLE_DOMAIN: Table = portable::table::<PortableSingleDomain>();
static PORTABLE_MULTI_DOMAIN: Table = portable::table::<PortableMultiDomain>();

// SAFETY, for all four: `Tree::with_build` checks the processor before it takes the table.
#[cfg(target_arch = "x86_64")]
build_settings!(FastSingleDomain, SingleDomain, unsafe {
    InstructionSet::x86_64_v3()
});
#[cfg(target_arch = "x86_64")]
build_settings!(FastMultiDomain, MultiDomain, unsafe {
    InstructionSet::x86_64_v3()
});
#[cfg(target_arch = "x86_64")]
build_functions!(fast, #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]);

// With `RCpc` loads, the walk with acquire loads is the faster one.
#[cfg(target_arch = "aarch64")]
build_settings!(
    FastSingleDomain,
    SingleDomain,
    unsafe { InstructionSet::aarch64_lse_rcpc() },
    false
);
#[cfg(target_arch = "aarch64")]
build_settings!(
    FastMultiDomain,
    MultiDomain,
    unsafe { InstructionSet::aarch64_lse_rcpc() },
    false
);
#[cfg(target_arch = "aarch64")]
build_functions!(fast, #[target_feature(enable = "lse,rcpc")]);

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static FAST_SINGLE_DOMAIN: Table = fast::table::<FastSingleDomain>();
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static FAST_MULTI_DOMAIN: Table = fast::table::<FastMultiDomain>();

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
use self::{
    PORTABLE_MULTI_DOMAIN as FAST_MULTI_DOMAIN, PORTABLE_SINGLE_DOMAIN as FAST_SINGLE_DOMAIN,
};

/// Returns the table of a build for the topology of a layout.
pub const fn table_of(build: Build, layout: Layout<'_>) -> &'static Table {
    match (build, layout) {
        (Build::Portable, Layout::SingleDomain(_)) => &PORTABLE_SINGLE_DOMAIN,
        (Build::Portable, Layout::MultiDomain(_) | Layout::Domains(_)) => &PORTABLE_MULTI_DOMAIN,
        (Build::Fast, Layout::SingleDomain(_)) => &FAST_SINGLE_DOMAIN,
        (Build::Fast, Layout::MultiDomain(_) | Layout::Domains(_)) => &FAST_MULTI_DOMAIN,
    }
}
