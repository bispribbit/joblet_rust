// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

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

use core::any::TypeId;
use core::ops::Range;
use core::ptr::NonNull;
use core::sync::atomic::{
    AtomicBool, AtomicU32,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use core::time::Duration;
use std::time::Instant;

use joblet::{
    ContextValidation, HAS_ASSERT_CHECKS, IdleWakeMode, Joblet, NoIdleWake, SingleDomain,
    ThreadContext, Tree, TreeSettings, TreeStats, tree_settings,
};
use parking_lot::Mutex;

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
    /// The default of every option on this target. Each of the settings below overrides a single one, and they all keep
    /// the rest.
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
    /// A variant of its own, because no other one clears the bit of the leaf that the context adds to right away. The
    /// stress tests that look for stranded work are sized against that path.
    pub struct NoDeferClear {
        const DEFER_CACHED_LEAF_CLEAR: bool = false;
    }
}
tree_settings! {
    /// A second copy of the whole drain, with the reservation and the clear of an emptied leaf, that no other variant
    /// compiles.
    pub struct NoDrainSplit {
        const SPLIT_DRAIN: bool = false;
    }
}
tree_settings! {
    /// Shows that the tests which hand a tree the context of another one are guarded, see [`catches_foreign_contexts`].
    pub struct NoValidateContext {
        // SAFETY: only a test that skips this variant hands a tree the context of another one.
        const CONTEXT_VALIDATION: ContextValidation = unsafe { ContextValidation::unchecked() };
    }
}
tree_settings! {
    /// The two walks have a variant each, because the default depends on the target.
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

/// Declares settings with the defaults, and the same settings with every option flipped.
macro_rules! settings_and_flipped {
    ($name:ident, $flipped:ident { $($body:tt)* }) => {
        joblet::tree_settings! {
            struct $name { $($body)* }
        }
        joblet::tree_settings! {
            struct $flipped {
                $($body)*
                const FREE_ENTRY_RELEASE_CACHE: bool = false;
                const FREE_ENTRY_CACHE_BY_POINTER: bool =
                    !<$crate::common::Defaults as joblet::TreeSettings>::FREE_ENTRY_CACHE_BY_POINTER;
                const DEFER_CACHED_LEAF_CLEAR: bool = false;
                const SPLIT_DRAIN: bool = false;
                const RELAXED_PRIORITY_WALK: bool =
                    !<$crate::common::Defaults as joblet::TreeSettings>::RELAXED_PRIORITY_WALK;
                const CONTEXT_VALIDATION: joblet::ContextValidation =
                    <$crate::common::NoValidateContext as joblet::TreeSettings>::CONTEXT_VALIDATION;
            }
        }
    };
}

pub(crate) use settings_and_flipped;

/// Runs every `fn name<S>()` with the default settings and with the flipped ones, as `name::defaults` and
/// `name::flipped`. The settings come from [`settings_and_flipped!`].
macro_rules! settings_tests {
    ([$defaults:ident, $flipped:ident] $($name:ident),* $(,)?) => {
        $(
            mod $name {
                #[test]
                fn defaults() {
                    super::$name::<super::$defaults>();
                }

                #[test]
                fn flipped() {
                    super::$name::<super::$flipped>();
                }
            }
        )*
    };
}

pub(crate) use settings_tests;

/// The number of priorities of the common tests.
pub const NUM_PRIORITIES: usize = 4;

/// Well below the capacity of a subtree, so that tests stay on the common paths of the adds and removals. Tests that
/// fill or overflow a subtree compute their counts from the constants of the tree.
pub const NUM_TEST_JOBLETS_PER_PRIORITY: u32 = 500;
pub const NUM_TEST_JOBLETS: u32 = NUM_PRIORITIES as u32 * NUM_TEST_JOBLETS_PER_PRIORITY;

pub type TestTree<S> = Tree<NUM_PRIORITIES, S>;
pub type TestContext<'tree, S> = ThreadContext<'tree, NUM_PRIORITIES, S>;

/// Counts the entries that are free or hold a resident joblet.
///
/// This is the capacity of the tree once every context is flushed. Another number means that an entry was assigned
/// twice, or that one leaked. It returns the count, so that a failed assert prints the exact numbers.
pub const fn num_accounted_entries<const N: usize>(stats: &TreeStats<N>) -> u32 {
    stats.num_free_entries + stats.num_total_joblets - stats.num_spilled_joblets
}

/// Flushes the contexts and returns the statistics of their tree.
///
/// A context holds free entries between operations, and the statistics do not count them until a flush returns them.
/// Flush only where a test measures, so that the rest of it still exercises the caches.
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

    /// Returns the pointers that a batch add takes.
    pub fn pointers(&self, indices: Range<u32>) -> Vec<NonNull<Joblet>> {
        indices.map(|index| self.get(index)).collect()
    }

    /// Returns the index of a joblet that a tree returned, or `None` if it is not one of these.
    pub fn try_index_of(&self, joblet: NonNull<Joblet>) -> Option<u32> {
        let offset = joblet.as_ptr().addr().wrapping_sub(self.0.as_ptr().addr());

        (offset < size_of_val(&*self.0) && offset.is_multiple_of(size_of::<Joblet>()))
            .then_some((offset / size_of::<Joblet>()) as u32)
    }

    /// Returns the index of a joblet that a tree returned. Panics if it is not one of these.
    pub fn index_of(&self, joblet: NonNull<Joblet>) -> u32 {
        self.try_index_of(joblet)
            .expect("the tree returned a joblet that nobody added")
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

/// Returns false for settings that let a context of another tree through: without the validation, only the assert checks
/// catch it, and in a release build it is undefined behavior.
pub fn catches_foreign_contexts<S: TreeSettings>() -> bool {
    HAS_ASSERT_CHECKS || TypeId::of::<S>() != TypeId::of::<NoValidateContext>()
}

/// Adds a range of the joblets, all at the same priority.
pub fn add_range<const N: usize, S: TreeSettings<Handle = NonNull<Joblet>>>(
    tree: &Tree<N, S>,
    context: &mut ThreadContext<'_, N, S>,
    joblets: &Joblets,
    indices: Range<u32>,
    priority: impl Into<u32>,
) {
    let priority = priority.into();

    for index in indices {
        add(tree, context, joblets.get(index), priority);
    }
}

/// Removes joblets until the first miss, and returns their indices in the order of the removals.
pub fn drain<const N: usize, S: TreeSettings<Handle = NonNull<Joblet>>>(
    tree: &Tree<N, S>,
    context: &mut ThreadContext<'_, N, S>,
    joblets: &Joblets,
) -> Vec<u32> {
    core::iter::from_fn(|| tree.try_remove(context))
        .map(|joblet| joblets.index_of(joblet))
        .collect()
}

/// Removes joblets until the first miss, and returns how many there were.
pub fn drain_and_count<const N: usize, S: TreeSettings>(
    tree: &Tree<N, S>,
    context: &mut ThreadContext<'_, N, S>,
) -> u32 {
    core::iter::from_fn(|| tree.try_remove(context)).count() as u32
}

/// Checks that these are the indices of `expected`, once each, in any order.
pub fn assert_each_removed_once(mut removed: Vec<u32>, expected: Range<u32>) {
    assert_eq!(removed.len(), expected.len(), "removed joblets");

    removed.sort_unstable();
    assert!(
        removed.into_iter().eq(expected),
        "a joblet came back twice, and another one never"
    );
}

/// Flushes the contexts, and checks that the tree is empty and that every entry came back.
///
/// The entries that a context caches do not count as free, so no other context may hold any.
pub fn assert_empty<'context, 'tree: 'context, const N: usize, S: TreeSettings + 'context>(
    tree: &Tree<N, S>,
    contexts: impl IntoIterator<Item = &'context mut ThreadContext<'tree, N, S>>,
) {
    for context in contexts {
        context.flush();
    }

    let stats = tree.stats();

    assert_eq!(stats.num_total_joblets, 0, "joblets in the tree");
    assert_eq!(stats.num_spilled_joblets, 0, "spilled joblets");
    assert_eq!(stats.num_free_entries, tree.capacity(), "free entries");
}

/// Checks that every entry holds a joblet, and that `num_spilled` more wait on the spill lists.
pub fn assert_full<const N: usize, S: TreeSettings>(tree: &Tree<N, S>, num_spilled: u32) {
    let stats = tree.stats();

    assert_eq!(
        stats.num_total_joblets,
        tree.capacity() + num_spilled,
        "joblets in the tree"
    );
    assert_eq!(stats.num_spilled_joblets, num_spilled, "spilled joblets");
    assert_eq!(stats.num_free_entries, 0, "free entries");
}

/// Counts the removals of every joblet, from any thread.
///
/// Workers record what they see and the test checks it after they are done: a panic in one worker would leave the
/// others waiting for its joblets forever.
pub struct Tally<'joblets> {
    joblets: &'joblets Joblets,
    num_times_removed: Vec<AtomicU32>,
    num_removed: AtomicU32,
    num_unknown: AtomicU32,
}

impl<'joblets> Tally<'joblets> {
    pub fn new(joblets: &'joblets Joblets) -> Self {
        Self {
            joblets,
            num_times_removed: (0..joblets.len()).map(|_| AtomicU32::new(0)).collect(),
            num_removed: AtomicU32::new(0),
            num_unknown: AtomicU32::new(0),
        }
    }

    pub fn record(&self, joblet: NonNull<Joblet>) {
        self.joblets
            .try_index_of(joblet)
            .map_or(&self.num_unknown, |index| {
                &self.num_times_removed[index as usize]
            })
            .fetch_add(1, Relaxed);
        self.num_removed.fetch_add(1, Release);
    }

    pub const fn num_joblets(&self) -> u32 {
        self.joblets.len()
    }

    /// Returns the number of removals so far.
    pub fn num_removed(&self) -> u32 {
        self.num_removed.load(Acquire)
    }

    /// Returns the number of removals of joblets that nobody added.
    pub fn num_unknown(&self) -> u32 {
        self.num_unknown.load(Relaxed)
    }

    /// Returns how many joblets were not removed exactly `num_times`.
    pub fn num_not_removed(&self, num_times: u32) -> usize {
        self.num_times_removed
            .iter()
            .filter(|count| count.load(Relaxed) != num_times)
            .count()
    }

    /// Checks that every joblet was removed once.
    pub fn assert_complete(&self) {
        assert_eq!(self.num_unknown(), 0, "unknown joblets");
        assert_eq!(self.num_not_removed(1), 0, "joblets lost or removed twice");
        assert_eq!(self.num_removed(), self.num_joblets(), "removed joblets");
    }
}

/// A `SplitMix64` generator, in place of the `std::mt19937` of the C++ tests: they only need a mix that repeats.
pub struct Random(u64);

impl Random {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Returns a number below `end`.
    pub const fn below(&mut self, end: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

        ((mixed ^ (mixed >> 31)) % end as u64) as u32
    }

    /// Returns a priority of the common tests.
    pub const fn priority(&mut self) -> u32 {
        self.below(NUM_PRIORITIES as u32)
    }
}

/// Returns the number of hardware threads.
pub fn num_cores() -> u32 {
    std::thread::available_parallelism().map_or(4, |num_cores| num_cores.get() as u32)
}

/// Counts the calling thread as ready, and waits for the others, so that all of them start together.
pub fn wait_for_all(num_ready: &AtomicU32, num_threads: u32) {
    num_ready.fetch_add(1, AcqRel);

    while num_ready.load(Acquire) != num_threads {
        std::thread::yield_now();
    }
}

/// Sets the flag when the thread that holds it panics, so that the others stop to wait for its removals.
pub struct StopOnPanic<'a>(pub &'a AtomicBool);

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Relaxed);
        }
    }
}

/// Runs a closure at the end of a scope, also when the scope panics: workers would wait for ever for a producer that is
/// gone.
pub struct OnDrop<F: Fn()>(pub F);

impl<F: Fn()> Drop for OnDrop<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

/// One stress test at a time, as the C++ suite runs them: they would take the cores from each other, and the races
/// with few workers need every thread on a core of its own.
pub static STRESS_LOCK: Mutex<()> = Mutex::new(());

/// How long a test waits for the next sign of progress before it fails.
pub const HANG_TIMEOUT: Duration = Duration::from_secs(30);

/// Tells a hang from slow progress, for a thread that polls a counter. Slow is fine: on a busy machine, oversubscribed
/// workers can take a while.
pub struct HangDetector<'a> {
    num_done: &'a AtomicU32,
    num_seen: u32,
    num_polls: u32,
    deadline: Instant,
}

impl<'a> HangDetector<'a> {
    pub fn new(num_done: &'a AtomicU32) -> Self {
        Self {
            num_done,
            num_seen: 0,
            num_polls: 0,
            deadline: Instant::now() + HANG_TIMEOUT,
        }
    }

    /// Call it once per poll. Returns true when the counter stood still for [`HANG_TIMEOUT`].
    pub fn has_hung(&mut self) -> bool {
        self.num_polls = self.num_polls.wrapping_add(1);

        // Reading the clock costs more than a poll, so do it rarely.
        if !self.num_polls.is_multiple_of(1024) {
            return false;
        }

        let now = Instant::now();
        let num_done = self.num_done.load(Relaxed);

        if num_done != self.num_seen {
            self.num_seen = num_done;
            self.deadline = now + HANG_TIMEOUT;
        }

        now >= self.deadline
    }
}

/// What a joblet of a [`JobPool`] stands for.
pub struct Job {
    /// How many generations of descendants it adds when it runs.
    pub num_generations: AtomicU32,
    pub priority: AtomicU32,
}

/// The jobs of a run, each used once, so that none is reused while the tree still holds it.
pub struct JobPool {
    joblets: Joblets,
    jobs: Box<[Job]>,
    num_used: AtomicU32,
}

impl JobPool {
    pub fn new(num_jobs: u32) -> Self {
        Self {
            joblets: Joblets::new(num_jobs),
            jobs: (0..num_jobs)
                .map(|_| Job {
                    num_generations: AtomicU32::new(0),
                    priority: AtomicU32::new(0),
                })
                .collect(),
            num_used: AtomicU32::new(0),
        }
    }

    /// Takes a new job out of the pool. The add that follows publishes its fields.
    pub fn take(&self, num_generations: u32, priority: u32) -> NonNull<Joblet> {
        let index = self.num_used.fetch_add(1, Relaxed);
        let job = &self.jobs[index as usize];

        job.num_generations.store(num_generations, Relaxed);
        job.priority.store(priority, Relaxed);

        self.joblets.get(index)
    }

    pub fn job_of(&self, joblet: NonNull<Joblet>) -> &Job {
        &self.jobs[self.joblets.index_of(joblet) as usize]
    }
}
