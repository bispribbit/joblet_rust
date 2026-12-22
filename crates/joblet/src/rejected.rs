// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! What must not compile: the `static_assert` tests and the rejected concepts of the C++ library, as doctests.
//!
//! `compile_fail` accepts any error, so every group starts with the same program in a form that compiles.

/// A subtree has a power of 2 of leaves, up to 64. No context is needed to find out.
///
/// ```
/// joblet::tree_settings! {
///     struct Settings {
///         const NUM_LEAF_NODES_PER_SUBTREE: u32 = 8;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1);
/// assert!(tree.is_some());
/// ```
///
/// ```compile_fail
/// joblet::tree_settings! {
///     struct Settings {
///         const NUM_LEAF_NODES_PER_SUBTREE: u32 = 0;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1);
/// assert!(tree.is_some());
/// ```
///
/// ```compile_fail
/// joblet::tree_settings! {
///     struct Settings {
///         const NUM_LEAF_NODES_PER_SUBTREE: u32 = 6;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1);
/// assert!(tree.is_some());
/// ```
///
/// ```compile_fail
/// joblet::tree_settings! {
///     struct Settings {
///         const NUM_LEAF_NODES_PER_SUBTREE: u32 = 128;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1);
/// assert!(tree.is_some());
/// ```
struct LeafCounts;

/// A leaf has a power of 2 of entries, up to 64.
///
/// ```
/// joblet::tree_settings! {
///     struct Settings {
///         const NUM_JOBLETS_PER_LEAF_NODE: u32 = 8;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1);
/// assert!(tree.is_some());
/// ```
///
/// ```compile_fail
/// joblet::tree_settings! {
///     struct Settings {
///         const NUM_JOBLETS_PER_LEAF_NODE: u32 = 0;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1);
/// assert!(tree.is_some());
/// ```
///
/// ```compile_fail
/// joblet::tree_settings! {
///     struct Settings {
///         const NUM_JOBLETS_PER_LEAF_NODE: u32 = 6;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1);
/// assert!(tree.is_some());
/// ```
///
/// ```compile_fail
/// joblet::tree_settings! {
///     struct Settings {
///         const NUM_JOBLETS_PER_LEAF_NODE: u32 = 128;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1);
/// assert!(tree.is_some());
/// ```
struct EntryCounts;

/// A boost period is at least 1.
///
/// ```
/// joblet::tree_settings! {
///     struct Settings {
///         const BOOST_SPILLED_FIRST_PERIOD: u32 = 1;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1);
/// assert!(tree.is_some());
/// ```
///
/// ```compile_fail
/// joblet::tree_settings! {
///     struct Settings {
///         const BOOST_SPILLED_FIRST_PERIOD: u32 = 0;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1);
/// assert!(tree.is_some());
/// ```
struct BoostPeriods;

/// A tree has 1 to 15 priorities.
///
/// ```
/// let tree = joblet::Tree::<1>::new(1);
/// assert!(tree.is_some());
/// ```
///
/// ```
/// let tree = joblet::Tree::<15>::new(1);
/// assert!(tree.is_some());
/// ```
///
/// ```compile_fail
/// let tree = joblet::Tree::<0>::new(1);
/// assert!(tree.is_some());
/// ```
///
/// ```compile_fail
/// let tree = joblet::Tree::<16>::new(1);
/// assert!(tree.is_some());
/// ```
struct Priorities;

/// Starved removals need three priorities, and a context changes their period only where the settings turn them on.
///
/// ```
/// joblet::tree_settings! {
///     struct Settings {
///         const STARVED_REMOVAL_PERIOD: u32 = 16;
///     }
/// }
/// let tree = joblet::Tree::<3, Settings>::new(1).unwrap();
/// joblet::ThreadContext::new(&tree).set_starved_removal_period(4);
/// ```
///
/// ```compile_fail
/// joblet::tree_settings! {
///     struct Settings {
///         const STARVED_REMOVAL_PERIOD: u32 = 16;
///     }
/// }
/// let tree = joblet::Tree::<2, Settings>::new(1).unwrap();
/// ```
///
/// ```compile_fail
/// joblet::tree_settings! {
///     struct Settings {
///         const STARVED_REMOVAL_PERIOD: u32 = 0;
///     }
/// }
/// let tree = joblet::Tree::<3, Settings>::new(1).unwrap();
/// joblet::ThreadContext::new(&tree).set_starved_removal_period(4);
/// ```
struct StarvedRemovals;

/// A boost needs three priorities.
///
/// ```
/// let tree = joblet::Tree::<3>::new(1).unwrap();
/// tree.boost_n(&mut joblet::BoostContext::new(&tree), 1);
/// ```
///
/// ```compile_fail
/// let tree = joblet::Tree::<2>::new(1).unwrap();
/// tree.boost_n(&mut joblet::BoostContext::new(&tree), 1);
/// ```
struct Boosts;

/// A tree takes the thread contexts of its own type alone.
///
/// ```
/// let tree = joblet::Tree::<4>::new(1).unwrap();
/// tree.try_remove(&mut joblet::ThreadContext::new(&tree));
/// ```
///
/// ```compile_fail
/// let tree = joblet::Tree::<4>::new(1).unwrap();
/// let other = joblet::Tree::<5>::new(1).unwrap();
/// tree.try_remove(&mut joblet::ThreadContext::new(&other));
/// ```
///
/// ```compile_fail
/// let tree = joblet::Tree::<4>::new(1).unwrap();
/// let other = joblet::Tree::<4>::new(1).unwrap();
/// tree.try_remove(&mut joblet::BoostContext::new(&other));
/// ```
struct OtherContexts;

/// A context cannot outlive its tree.
///
/// ```compile_fail
/// let context;
/// {
///     let tree = joblet::Tree::<4>::new(1).unwrap();
///     context = joblet::ThreadContext::new(&tree);
/// }
/// context.subtree_index();
/// ```
struct OutlivedTrees;

/// Only a tree with idle wakes tracks idle workers.
///
/// ```
/// joblet::tree_settings! {
///     struct Settings {
///         type IdleWake = joblet::IdleWake;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1).unwrap();
/// tree.announce_idle(&joblet::ThreadContext::new(&tree));
/// assert!(!tree.idle_mask().is_empty());
/// ```
///
/// ```compile_fail
/// joblet::tree_settings! {
///     struct Settings {
///         type IdleWake = joblet::NoIdleWake;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::new(1).unwrap();
/// tree.announce_idle(&joblet::ThreadContext::new(&tree));
/// assert!(!tree.idle_mask().is_empty());
/// ```
struct IdleWakes;

/// Only a tree of several domains takes their sizes.
///
/// ```
/// joblet::tree_settings! {
///     struct Settings {
///         type Topology = joblet::MultiDomain;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::with_domains(&[1, 2]);
/// assert!(tree.is_some());
/// ```
///
/// ```compile_fail
/// joblet::tree_settings! {
///     struct Settings {
///         type Topology = joblet::SingleDomain;
///     }
/// }
/// let tree = joblet::Tree::<4, Settings>::with_domains(&[1, 2]);
/// assert!(tree.is_some());
/// ```
struct Domains;
