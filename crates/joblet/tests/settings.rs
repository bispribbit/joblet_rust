// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_tree_settings.cpp`.
//!
//! The settings are part of the type of a tree, and trees with different settings work in one program. These tests do
//! not use the variants of the common tests, so that `Tree<4>` always has the default settings.
//!
//! Every test case is ported, and so are the static assertions that accept something. The ones that reject something
//! need code that does not compile:
//!
//! * Settings with a missing or private base, or with a member of the wrong type, that is mutable or a function: the
//!   trait `TreeSettings` gives every setting its type, and an associated constant is always one.
//! * A boost period of 0, and leaf or entry counts that are not a power of 2 from 1 to 64: constant assertions of the
//!   library.
//! * A context of a tree with other settings, a boost context in place of a thread context, idle wake calls on a tree
//!   without them, a bare integer in place of an `IdleMask`: type errors.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::missing_assert_message,
    clippy::unwrap_used,
    reason = "generic test bodies, like the #[test] functions that these lints leave alone: a panic fails the test"
)]
#![expect(unsafe_code, reason = "the context validation is unsafe to turn off")]

mod common;

use core::any::TypeId;
use core::ptr::NonNull;

use common::{
    Joblets, NUM_PRIORITIES, TestSettings, add, add_range, assert_each_removed_once, assert_empty,
    drain, drain_and_count, num_accounted_entries,
};
use joblet::{
    BoostContext, ContextValidation, DefaultSettings, FALSE_SHARING_SIZE, IdleMask, IdleWake,
    IdleWakeMode, Joblet, NoIdleWake, SingleDomain, ThreadContext, Tree, TreeSettings,
    tree_settings,
};

tree_settings! {
    /// Every setting that does not change the interface or the order of the removals: the switches are inverted, and
    /// the boost period is another one.
    ///
    /// `STARVED_REMOVAL_PERIOD` stays 0, because these tests check the strict priority order. `Handle` and `IdleWake`
    /// keep their defaults, because they change the types of the interface. All three have test files of their own.
    struct Flipped {
        const FREE_ENTRY_RELEASE_CACHE: bool = !DefaultSettings::FREE_ENTRY_RELEASE_CACHE;
        const FREE_ENTRY_CACHE_BY_POINTER: bool = !DefaultSettings::FREE_ENTRY_CACHE_BY_POINTER;
        const DEFER_CACHED_LEAF_CLEAR: bool = !DefaultSettings::DEFER_CACHED_LEAF_CLEAR;
        const SPLIT_DRAIN: bool = !DefaultSettings::SPLIT_DRAIN;
        const RELAXED_PRIORITY_WALK: bool = !DefaultSettings::RELAXED_PRIORITY_WALK;
        // SAFETY: the tests hand every tree its own contexts.
        const CONTEXT_VALIDATION: ContextValidation = unsafe { ContextValidation::unchecked() };
        const BOOST_SPILLED_FIRST_PERIOD: u32 = DefaultSettings::BOOST_SPILLED_FIRST_PERIOD + 1;
    }
}

tree_settings! {
    struct Empty {}
}

tree_settings! {
    struct WithIdleWake {
        type IdleWake = IdleWake;
    }
}

/// Settings with another size. By hand: `tree_settings!` declares no generic types.
struct Size<const NUM_LEAVES: u32, const NUM_ENTRIES: u32>;

impl<const NUM_LEAVES: u32, const NUM_ENTRIES: u32> TreeSettings for Size<NUM_LEAVES, NUM_ENTRIES> {
    type Topology = SingleDomain;
    type Handle = NonNull<Joblet>;
    type IdleWake = NoIdleWake;

    const NUM_LEAF_NODES_PER_SUBTREE: u32 = NUM_LEAVES;
    const NUM_JOBLETS_PER_LEAF_NODE: u32 = NUM_ENTRIES;
}

type SmallLeafTree = Tree<4, Size<8, 64>>;
type TinyEntryTree = Tree<4, Size<64, 2>>;

// The default type arguments are the default settings.
const _: fn(Tree<4>) -> Tree<4, DefaultSettings> = |tree| tree;
const _: fn(ThreadContext<'_, 4>) -> ThreadContext<'_, 4, DefaultSettings> = |context| context;
const _: fn(BoostContext<'_, 4>) -> BoostContext<'_, 4, DefaultSettings> = |context| context;

// What an add returns: nothing, or the idle mask with idle wakes.
const _: fn(<<DefaultSettings as TreeSettings>::IdleWake as IdleWakeMode>::AddResult) = |()| ();
const _: fn(<<WithIdleWake as TreeSettings>::IdleWake as IdleWakeMode>::AddResult) -> IdleMask =
    |mask| mask;

// The calls that only trees with idle wakes have.
const _: fn(&Tree<4, WithIdleWake>, &ThreadContext<'_, 4, WithIdleWake>) = |tree, context| {
    tree.announce_idle(context);
    tree.cancel_idle(context);
    tree.claim_idle_worker(tree.idle_mask(), u64::MAX, u64::MAX);
};

// Only the leaf and entry counts change the capacity. No switch changes the size of a context.
const _: () = {
    assert!(
        Tree::<4>::NUM_JOBLETS_PER_SUBTREE == Tree::<4, Flipped>::NUM_JOBLETS_PER_SUBTREE,
        "the same capacity"
    );
    assert!(
        SmallLeafTree::NUM_JOBLETS_PER_SUBTREE == 512,
        "8 leaves of 64"
    );
    assert!(
        TinyEntryTree::NUM_JOBLETS_PER_SUBTREE == 128,
        "64 leaves of 2"
    );
    assert!(
        SmallLeafTree::size_in(64) < Tree::<4>::size_in(64),
        "fewer leaves take less memory"
    );
    assert!(
        size_of::<ThreadContext<'_, 4>>() == FALSE_SHARING_SIZE
            && size_of::<ThreadContext<'_, 4, Flipped>>() == FALSE_SHARING_SIZE,
        "a context fills one line"
    );
};

/// Builds a tree and a context with these settings, and uses them.
fn accepts<S: TestSettings>(num_joblets_per_subtree: u32) {
    let joblets = Joblets::new(1);
    let tree = Tree::<NUM_PRIORITIES, S>::new(1).unwrap();
    let mut context = ThreadContext::new(&tree);

    assert_eq!(tree.capacity(), num_joblets_per_subtree);

    add(&tree, &mut context, joblets.get(0), 0);
    assert_eq!(tree.try_remove(&mut context), Some(joblets.get(0)));
}

#[test]
fn accepts_every_leaf_and_entry_count() {
    accepts::<Empty>(4096);

    accepts::<Size<1, 64>>(64);
    accepts::<Size<2, 64>>(128);
    accepts::<Size<4, 64>>(256);
    accepts::<Size<8, 64>>(512);
    accepts::<Size<16, 64>>(1024);
    accepts::<Size<32, 64>>(2048);
    accepts::<Size<64, 64>>(4096);

    accepts::<Size<64, 1>>(64);
    accepts::<Size<64, 2>>(128);
    accepts::<Size<64, 4>>(256);
    accepts::<Size<64, 8>>(512);
    accepts::<Size<64, 16>>(1024);
    accepts::<Size<64, 32>>(2048);
}

/// Different settings make different types of trees and contexts.
#[test]
fn settings_are_part_of_the_type() {
    fn types_of<S: TreeSettings>() -> [TypeId; 3] {
        [
            TypeId::of::<Tree<4, S>>(),
            TypeId::of::<ThreadContext<'static, 4, S>>(),
            TypeId::of::<BoostContext<'static, 4, S>>(),
        ]
    }

    let default_types = types_of::<DefaultSettings>();

    for other_types in [
        types_of::<Flipped>(),
        types_of::<Size<8, 64>>(),
        types_of::<Size<64, 2>>(),
    ] {
        for (default_type, other_type) in default_types.iter().zip(&other_types) {
            assert_ne!(default_type, other_type);
        }
    }
}

/// Adds and removes in strict order across two subtrees, and checks that no entry gets lost.
fn adds_and_removes<S: TestSettings>() {
    const NUM_PER_PRIORITY: u32 = 200;

    let joblets = Joblets::new(NUM_PER_PRIORITY * NUM_PRIORITIES as u32);
    let tree = Tree::<NUM_PRIORITIES, S>::new(2).unwrap();
    let mut context = ThreadContext::new(&tree);
    let mut other_context = ThreadContext::new(&tree);

    // The least important joblets go in first, so that a removal in FIFO order would show. The most important ones go
    // into the other subtree, so that the removals also cross subtrees.
    for priority in (0..NUM_PRIORITIES as u32).rev() {
        let context = if priority == 0 {
            &mut other_context
        } else {
            &mut context
        };

        for index in 0..NUM_PER_PRIORITY {
            let joblet = joblets.get(priority * NUM_PER_PRIORITY + index);
            add(&tree, context, joblet, priority);
        }
    }

    context.flush();
    other_context.flush();

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, joblets.len());
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    let removed = drain(&tree, &mut context, &joblets);

    assert!(removed.is_sorted_by_key(|index| index / NUM_PER_PRIORITY));

    assert_each_removed_once(removed, 0..joblets.len());

    drop((context, other_context));

    assert_eq!(
        tree.capacity(),
        2 * Tree::<NUM_PRIORITIES, S>::NUM_JOBLETS_PER_SUBTREE
    );
    assert_empty(&tree, []);
}

/// Fills one subtree until it spills, boosts the low priority work, and checks that every joblet comes back.
fn boosts_and_removes<S: TestSettings>() {
    const NUM_SPILLED: u32 = 64;
    const LOW: u32 = NUM_PRIORITIES as u32 - 1;

    let num_low = Tree::<NUM_PRIORITIES, S>::NUM_JOBLETS_PER_SUBTREE + NUM_SPILLED;

    let joblets = Joblets::new(num_low + 1);
    let tree = Tree::<NUM_PRIORITIES, S>::new(1).unwrap();
    let mut context = ThreadContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    add_range(&tree, &mut context, &joblets, 0..num_low, LOW);

    // The low joblets now wait behind this one, which is what makes them starve for a boost.
    add(&tree, &mut context, joblets.get(num_low), 0);

    assert_ne!(tree.stats().num_spilled_joblets, 0);

    // More calls than the boost period of either tree, so that the spill lists get their turn.
    let num_boosted: u32 = (0..8).map(|_| tree.boost_n(&mut boost_context, 16)).sum();
    assert_ne!(num_boosted, 0);

    let num_removed = drain_and_count(&tree, &mut context);
    assert_eq!(num_removed, joblets.len());

    drop(context);
    assert_empty(&tree, []);
}

#[test]
fn default_settings_add_and_remove() {
    adds_and_removes::<DefaultSettings>();
}

#[test]
fn flipped_settings_add_and_remove() {
    adds_and_removes::<Flipped>();
}

#[test]
fn default_settings_boost() {
    boosts_and_removes::<DefaultSettings>();
}

#[test]
fn flipped_settings_boost() {
    boosts_and_removes::<Flipped>();
}

/// Both types of trees and contexts live side by side, each with its own state.
#[test]
fn two_trees_with_different_settings_work_side_by_side() {
    let joblets = Joblets::new(2);
    let default_tree = Tree::<4>::new(1).unwrap();
    let flipped_tree = Tree::<4, Flipped>::new(1).unwrap();
    let mut default_context = ThreadContext::new(&default_tree);
    let mut flipped_context = ThreadContext::new(&flipped_tree);

    // Both have the same type of statistics, which only depends on the number of priorities.
    assert_eq!(default_tree.stats(), flipped_tree.stats());

    add(&default_tree, &mut default_context, joblets.get(0), 1);
    add(&flipped_tree, &mut flipped_context, joblets.get(1), 2);

    assert_eq!(default_tree.stats().num_joblets, [0, 1, 0, 0]);
    assert_eq!(flipped_tree.stats().num_joblets, [0, 0, 1, 0]);

    assert_eq!(
        flipped_tree.try_remove(&mut flipped_context),
        Some(joblets.get(1))
    );
    assert_eq!(flipped_tree.try_remove(&mut flipped_context), None);
    assert_eq!(
        default_tree.try_remove(&mut default_context),
        Some(joblets.get(0))
    );
    assert_eq!(default_tree.try_remove(&mut default_context), None);
}
