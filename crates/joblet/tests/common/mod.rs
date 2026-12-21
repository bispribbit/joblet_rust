//! Helpers of the ported C++ tests, from `tests/sources/test_utils.h`.
//!
//! The C++ library builds its whole suite once per setting that it flips. Here, one binary runs every test once per
//! setting: write a test as a function that is generic over [`TestSettings`], and list it in [`variant_tests!`].

#![allow(
    clippy::allow_attributes,
    dead_code,
    unused_macros,
    unused_imports,
    unsafe_code,
    clippy::indexing_slicing,
    reason = "every test crate compiles this module and uses a part of it"
)]

use core::ptr::NonNull;

use joblet::{
    ContextValidation, IdleWakeMode, Joblet, NoIdleWake, SingleDomain, ThreadContext, Tree,
    TreeSettings, TreeStats, tree_settings,
};

/// The settings that the common tests run with: the default topology, without tags and idle wakes.
pub trait TestSettings:
    TreeSettings<Topology = SingleDomain, Handle = NonNull<Joblet>, IdleWake = NoIdleWake>
{
}

impl<S> TestSettings for S where
    S: TreeSettings<Topology = SingleDomain, Handle = NonNull<Joblet>, IdleWake = NoIdleWake>
{
}

tree_settings! {
    pub struct Defaults {}
}
tree_settings! {
    pub struct NoReleaseCache {
        const FREE_ENTRY_RELEASE_CACHE: bool = false;
    }
}
tree_settings! {
    pub struct CacheByIndex {
        const FREE_ENTRY_CACHE_BY_POINTER: bool = false;
    }
}
tree_settings! {
    pub struct CacheByPointer {
        const FREE_ENTRY_CACHE_BY_POINTER: bool = true;
    }
}
tree_settings! {
    pub struct NoDeferClear {
        const DEFER_CACHED_LEAF_CLEAR: bool = false;
    }
}
tree_settings! {
    pub struct NoDrainSplit {
        const SPLIT_DRAIN: bool = false;
    }
}
tree_settings! {
    pub struct NoValidateContext {
        // SAFETY: only a test that skips this variant hands a tree the context of another one.
        const CONTEXT_VALIDATION: ContextValidation = unsafe { ContextValidation::unchecked() };
    }
}
tree_settings! {
    pub struct AcquireWalk {
        const RELAXED_PRIORITY_WALK: bool = false;
    }
}
tree_settings! {
    pub struct RelaxedWalk {
        const RELAXED_PRIORITY_WALK: bool = true;
    }
}

/// Runs `fn name<S: TestSettings>()` once per variant of the settings, as `name::<variant>`.
macro_rules! variant_tests {
    ($($name:ident),* $(,)?) => {
        $(
            mod $name {
                use crate::common;

                #[test]
                fn defaults() {
                    super::$name::<common::Defaults>();
                }

                #[test]
                fn no_release_cache() {
                    super::$name::<common::NoReleaseCache>();
                }

                // The default is one of these two, and one of the two walks below, on every target.
                #[test]
                #[cfg(target_arch = "aarch64")]
                fn cache_by_index() {
                    super::$name::<common::CacheByIndex>();
                }

                #[test]
                #[cfg(not(target_arch = "aarch64"))]
                fn cache_by_pointer() {
                    super::$name::<common::CacheByPointer>();
                }

                #[test]
                fn no_defer_clear() {
                    super::$name::<common::NoDeferClear>();
                }

                #[test]
                fn no_drain_split() {
                    super::$name::<common::NoDrainSplit>();
                }

                #[test]
                fn no_validate_context() {
                    super::$name::<common::NoValidateContext>();
                }

                #[test]
                #[cfg(target_arch = "aarch64")]
                fn acquire_walk() {
                    super::$name::<common::AcquireWalk>();
                }

                #[test]
                fn relaxed_walk() {
                    super::$name::<common::RelaxedWalk>();
                }
            }
        )*
    };
}

pub(crate) use variant_tests;

/// The number of priorities of the common tests.
pub const NUM_PRIORITIES: usize = 4;

/// Well below the capacity of a subtree, so that tests stay on the common paths.
pub const NUM_TEST_JOBLETS_PER_PRIORITY: u32 = 500;
pub const NUM_TEST_JOBLETS: u32 = NUM_PRIORITIES as u32 * NUM_TEST_JOBLETS_PER_PRIORITY;

pub type TestTree<S> = Tree<NUM_PRIORITIES, S>;
pub type TestContext<'tree, S> = ThreadContext<'tree, NUM_PRIORITIES, S>;

/// The entries that are free or hold a resident joblet: the capacity of the tree once every context is flushed.
pub const fn num_accounted_entries<const N: usize>(stats: &TreeStats<N>) -> u32 {
    stats.num_free_entries + stats.num_total_joblets - stats.num_spilled_joblets
}

/// Flushes the contexts and returns the statistics of their tree.
pub fn flushed_stats<const N: usize, S: TreeSettings>(
    tree: &Tree<N, S>,
    contexts: &mut [&mut ThreadContext<'_, N, S>],
) -> TreeStats<N> {
    for context in contexts {
        context.flush();
    }

    tree.stats()
}

/// Joblets that stay in place until they are dropped, for trees that borrow them by pointer.
///
/// Declare it before the tree, so that it is dropped after the tree.
pub struct Joblets(Box<[Joblet]>);

impl Joblets {
    pub fn new(num_joblets: u32) -> Self {
        Self((0..num_joblets).map(|_| Joblet::new()).collect())
    }

    pub const fn len(&self) -> u32 {
        self.0.len() as u32
    }

    /// Returns the pointer to a joblet that an add takes.
    pub fn get(&self, index: u32) -> NonNull<Joblet> {
        NonNull::from(&self.0[index as usize])
    }

    /// Returns the index of a joblet that a tree returned. Panics if it is not one of these.
    pub fn index_of(&self, joblet: NonNull<Joblet>) -> u32 {
        let offset = joblet.as_ptr().addr().wrapping_sub(self.0.as_ptr().addr());

        assert!(
            offset < size_of_val(&*self.0) && offset.is_multiple_of(size_of::<Joblet>()),
            "the tree returned a joblet that nobody added"
        );

        (offset / size_of::<Joblet>()) as u32
    }
}

/// [`Tree::add`] for tests.
///
/// The caller upholds its contract: the joblet outlives its stay in the tree, is in no tree, and `priority` is valid.
/// Debug builds of the library check the last two.
pub fn add<const N: usize, S: TreeSettings>(
    tree: &Tree<N, S>,
    context: &mut ThreadContext<'_, N, S>,
    joblet: S::Handle,
    priority: u32,
) -> <S::IdleWake as IdleWakeMode>::AddResult {
    // SAFETY: see the documentation of this function.
    unsafe { tree.add(context, joblet, priority) }
}

/// [`Tree::add_batch`] for tests, see [`add`].
pub fn add_batch<const N: usize, S: TreeSettings>(
    tree: &Tree<N, S>,
    context: &mut ThreadContext<'_, N, S>,
    joblets: &[S::Handle],
    priority: u32,
) -> <S::IdleWake as IdleWakeMode>::AddResult {
    // SAFETY: see the documentation of `add`.
    unsafe { tree.add_batch(context, joblets, priority) }
}

/// Runs `test`, and returns true if it panics.
pub fn panics(test: impl FnOnce()) -> bool {
    std::panic::catch_unwind(core::panic::AssertUnwindSafe(test)).is_err()
}
