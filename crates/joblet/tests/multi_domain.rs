//! Port of `tests/sources/test_joblet_tree_multi_domain.cpp`.
//!
//! A tree with the topology [`MultiDomain`] has four levels: up to 64 domains with 1 to 64 subtrees each.
//!
//! Not ported: a context for an invalid tree and the domains of one, because the constructors return `None` instead,
//! a null array of domain sizes, because a slice is never null, and the sizes of trees that cannot exist, because
//! [`Tree::size_in`] panics on them, which is checked here.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::indexing_slicing,
    clippy::missing_assert_message,
    clippy::unwrap_used,
    reason = "generic test bodies, like the #[test] functions that these lints leave alone: a panic fails the test"
)]

mod common;

use core::mem::MaybeUninit;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use core::time::Duration;
use std::time::Instant;

use common::{Joblets, NUM_PRIORITIES, add, flushed_stats, num_accounted_entries, panics};
use joblet::{
    BoostContext, IdleMask, IdleWake, Joblet, JobletPtr, MultiDomain, NoIdleWake, ThreadContext,
    Tree, TreeSettings, tree_settings,
};

/// Settings with several domains, without tags and idle wakes.
trait MultiSettings:
    TreeSettings<Topology = MultiDomain, Handle = NonNull<Joblet>, IdleWake = NoIdleWake>
{
}

impl<S> MultiSettings for S where
    S: TreeSettings<Topology = MultiDomain, Handle = NonNull<Joblet>, IdleWake = NoIdleWake>
{
}

/// Declares settings with the defaults, and the same settings with every option flipped.
macro_rules! settings_and_flipped {
    ($name:ident, $flipped:ident { $($body:tt)* }) => {
        tree_settings! {
            struct $name { $($body)* }
        }
        tree_settings! {
            struct $flipped {
                $($body)*
                const FREE_ENTRY_RELEASE_CACHE: bool = false;
                const FREE_ENTRY_CACHE_BY_POINTER: bool =
                    !<common::Defaults as TreeSettings>::FREE_ENTRY_CACHE_BY_POINTER;
                const DEFER_CACHED_LEAF_CLEAR: bool = false;
                const SPLIT_DRAIN: bool = false;
                const RELAXED_PRIORITY_WALK: bool =
                    !<common::Defaults as TreeSettings>::RELAXED_PRIORITY_WALK;
                const CONTEXT_VALIDATION: joblet::ContextValidation =
                    <common::NoValidateContext as TreeSettings>::CONTEXT_VALIDATION;
            }
        }
    };
}

settings_and_flipped! {
    Multi, MultiFlipped {
        type Topology = MultiDomain;
    }
}

// Subtrees of 8 entries, so that a few joblets fill a tree, and a tree of 4096 subtrees stays small.
settings_and_flipped! {
    Small, SmallFlipped {
        type Topology = MultiDomain;
        const NUM_LEAF_NODES_PER_SUBTREE: u32 = 2;
        const NUM_JOBLETS_PER_LEAF_NODE: u32 = 4;
    }
}

settings_and_flipped! {
    Starved, StarvedFlipped {
        type Topology = MultiDomain;
        const STARVED_REMOVAL_PERIOD: u32 = 4;
    }
}

settings_and_flipped! {
    Tagged, TaggedFlipped {
        type Topology = MultiDomain;
        type Handle = JobletPtr;
    }
}

settings_and_flipped! {
    Idle, IdleFlipped {
        type Topology = MultiDomain;
        type IdleWake = IdleWake;
    }
}

/// Runs every `fn name<S>()` with the default settings and with the flipped ones.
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

settings_tests! {
    [Multi, MultiFlipped]
    lays_out_uniform_domains_of_64,
    lays_out_the_domains_of_the_caller,
    builds_in_the_buffer_of_the_caller,
    reaches_every_subtree_of_uneven_domains,
    removes_in_priority_order_across_domains,
    limits_a_masked_removal_to_the_domains_of_its_steal_mask,
}

settings_tests! {
    [Small, SmallFlipped]
    lays_out_up_to_64_domains,
    reaches_every_subtree_of_uniform_domains,
    borrows_free_entries_from_other_domains_before_it_spills,
    evicts_and_spills_when_full_and_hands_every_joblet_back,
    takes_spilled_work_in_a_masked_removal,
    answers_contains_below_across_domains,
    raises_resident_and_spilled_joblets_with_boost_n,
    walks_spilled_boost_cursor_across_domains_in_subtree_order,
    misses_no_work_when_no_other_call_runs,
    strands_no_work_and_no_free_entry_under_concurrent_adds_and_removals,
    strands_no_work_and_no_free_entry_with_more_than_64_threads,
}

settings_tests! {
    [Starved, StarvedFlipped]
    serves_a_starved_priority_from_another_domain,
}

settings_tests! {
    [Tagged, TaggedFlipped]
    keeps_the_tags,
}

settings_tests! {
    [Idle, IdleFlipped]
    returns_the_idle_bit_of_a_domain_to_an_add,
}

type MultiTree<S> = Tree<NUM_PRIORITIES, S>;
type MultiContext<'tree, S> = ThreadContext<'tree, NUM_PRIORITIES, S>;

const _: () = {
    type Tree = MultiTree<Multi>;

    assert!(Tree::MAX_SUBTREES == 4096);
    assert!(size_of::<Tree>().is_multiple_of(Tree::BUFFER_ALIGNMENT));
    assert!(Tree::size_in(65) > Tree::size_in(64));

    // Domains of the caller take at least the memory of the uniform ones.
    assert!(Tree::size_with_domains_in(&[48, 48]) == Tree::size_in(96));
    assert!(Tree::size_with_domains_in(&[1, 3, 4]) >= Tree::size_in(8));
};

/// Creates a context for every subtree, in their order.
fn bind_all<S: MultiSettings>(tree: &MultiTree<S>) -> Vec<MultiContext<'_, S>> {
    (0..tree.num_subtrees())
        .map(|subtree_index| MultiContext::with_subtree(tree, subtree_index))
        .collect()
}

/// Calls `remove` until it returned `num_joblets` joblets, or until it missed 16 times in a row.
///
/// A removal is best effort: it misses when it finds the trace of work that is gone.
fn remove_all<T>(num_joblets: u32, mut remove: impl FnMut() -> Option<T>) -> Vec<T> {
    (0..num_joblets)
        .map_while(|_| (0..16).find_map(|_| remove()))
        .collect()
}

/// Checks that the tree is empty, and that every entry came back.
fn assert_recovered<S: MultiSettings>(tree: &MultiTree<S>, contexts: &mut [MultiContext<'_, S>]) {
    let stats = flushed_stats(tree, &mut contexts.iter_mut().collect::<Vec<_>>());

    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

/// Checks that the tree has these domains, with consecutive subtrees.
fn assert_layout<S: MultiSettings>(tree: &MultiTree<S>, domain_sizes: &[u32]) {
    assert_eq!(tree.num_domains(), domain_sizes.len() as u32);

    let mut first_subtree_index = 0;

    for (domain_index, &domain_size) in (0..).zip(domain_sizes) {
        assert_eq!(tree.domain_size(domain_index), domain_size);

        for local_index in 0..domain_size {
            let subtree_index = first_subtree_index + local_index;

            assert_eq!(
                tree.subtree_index_of(domain_index, local_index),
                subtree_index
            );
            assert_eq!(tree.domain_index_of(subtree_index), domain_index);
        }

        first_subtree_index += domain_size;
    }

    let stats = tree.stats();
    assert_eq!(stats.num_subtrees, first_subtree_index);
    assert_eq!(
        stats.num_free_entries,
        first_subtree_index * MultiTree::<S>::NUM_JOBLETS_PER_SUBTREE
    );
}

fn lays_out_uniform_domains_of_64<S: MultiSettings>() {
    let layouts: [&[u32]; 6] = [
        &[1],
        &[64],
        &[64, 1],
        &[64, 32],
        &[64, 64],
        &[64, 64, 64, 64],
    ];

    for domain_sizes in layouts {
        let tree = MultiTree::<S>::new(domain_sizes.iter().sum()).unwrap();
        assert_layout(&tree, domain_sizes);
    }

    for num_subtrees in [0, 4097] {
        assert!(MultiTree::<S>::new(num_subtrees).is_none());
        assert!(panics(|| {
            MultiTree::<S>::size_in(num_subtrees);
        }));
    }
}

fn lays_out_the_domains_of_the_caller<S: MultiSettings>() {
    let layouts: [&[u32]; 3] = [&[1, 3, 4], &[48, 48], &[32, 64]];

    for domain_sizes in layouts {
        let tree = MultiTree::<S>::with_domains(domain_sizes).unwrap();
        assert_layout(&tree, domain_sizes);
    }

    let invalid_layouts: [&[u32]; 3] = [&[2, 0, 3], &[65], &[]];

    for domain_sizes in invalid_layouts {
        assert!(MultiTree::<S>::with_domains(domain_sizes).is_none());
    }
}

fn lays_out_up_to_64_domains<S: MultiSettings>() {
    assert!(MultiTree::<S>::with_domains(&[1; 65]).is_none());

    let tree = MultiTree::<S>::with_domains(&[64; 64]).unwrap();
    assert_eq!(tree.stats().num_subtrees, 4096);
    assert_eq!(tree.domain_index_of(4095), 63);
}

fn builds_in_the_buffer_of_the_caller<S: MultiSettings>() {
    const DOMAIN_SIZES: [u32; 3] = [1, 3, 4];

    let size = MultiTree::<S>::size_with_domains_in(&DOMAIN_SIZES);
    let alignment = MultiTree::<S>::BUFFER_ALIGNMENT;
    let mut buffer = vec![MaybeUninit::uninit(); size + alignment];
    let start = buffer.as_ptr().align_offset(alignment);
    let buffer = &mut buffer[start..start + size];

    assert!(MultiTree::<S>::with_domains_in(&mut buffer[..size - 1], &DOMAIN_SIZES).is_none());

    {
        let joblets = Joblets::new(1);
        let joblet = joblets.get(0);
        let tree = MultiTree::<S>::with_domains_in(buffer, &DOMAIN_SIZES).unwrap();
        assert_layout(&tree, &DOMAIN_SIZES);

        let mut context = MultiContext::with_subtree(&tree, 7);
        add(&tree, &mut context, joblet, 2);
        assert_eq!(tree.try_remove(&mut context), Some(joblet));
    }

    // Another tree in the same buffer.
    let uniform_size = MultiTree::<S>::size_in(8);
    let tree = MultiTree::<S>::new_in(&mut buffer[..uniform_size], 8).unwrap();
    assert_layout(&tree, &[8]);
}

/// Checks that a context finds a joblet wherever another one added it.
fn check_reach<S: MultiSettings>(tree: &MultiTree<S>) {
    let num_subtrees = tree.num_subtrees();
    let joblets = Joblets::new(1);
    let joblet = joblets.get(0);

    // A large tree in steps of a prime number, which visit every domain.
    let step = if num_subtrees > 64 { 61 } else { 1 };

    for adder_index in (0..num_subtrees).step_by(step) {
        let taker_index = (adder_index * 7 + num_subtrees / 2 + 1) % num_subtrees;

        let mut adder = MultiContext::with_subtree(tree, adder_index);
        let mut taker = MultiContext::with_subtree(tree, taker_index);

        add(tree, &mut adder, joblet, adder_index % 4);

        let removed = (0..4).find_map(|_| tree.try_remove(&mut taker));
        assert_eq!(
            removed,
            Some(joblet),
            "adder {adder_index}, taker {taker_index}"
        );
        assert_eq!(tree.try_remove(&mut taker), None);
        assert_eq!(tree.try_remove(&mut adder), None);
    }
}

fn reaches_every_subtree_of_uneven_domains<S: MultiSettings>() {
    check_reach(&MultiTree::<S>::with_domains(&[1, 3, 4]).unwrap());
    check_reach(&MultiTree::<S>::with_domains(&[32, 64]).unwrap());
}

fn reaches_every_subtree_of_uniform_domains<S: MultiSettings>() {
    for num_subtrees in [65, 96, 128, 256, 4096] {
        check_reach(&MultiTree::<S>::new(num_subtrees).unwrap());
    }
}

fn removes_in_priority_order_across_domains<S: MultiSettings>() {
    let priority_of = |index| index * 5 % 4;

    let tree = MultiTree::<S>::with_domains(&[1, 3, 4]).unwrap();
    let joblets = Joblets::new(tree.num_subtrees() * 16);
    let mut contexts = bind_all(&tree);
    let num_contexts = contexts.len();

    for index in 0..joblets.len() {
        let context = &mut contexts[index as usize % num_contexts];
        add(&tree, context, joblets.get(index), priority_of(index));
    }

    let removed = remove_all(joblets.len(), || tree.try_remove(&mut contexts[2]));
    assert_eq!(removed.len(), joblets.len() as usize);
    assert!(
        removed
            .into_iter()
            .map(|joblet| priority_of(joblets.index_of(joblet)))
            .is_sorted()
    );

    assert_recovered(&tree, &mut contexts);
}

fn borrows_free_entries_from_other_domains_before_it_spills<S: MultiSettings>() {
    let tree = MultiTree::<S>::with_domains(&[2, 3]).unwrap();
    let capacity = tree.capacity();
    let joblets = Joblets::new(capacity * 2);

    // One context fills the whole tree: it borrows from its own domain first, and then from the other one.
    let mut adder = MultiContext::with_subtree(&tree, 4);

    for index in 0..capacity {
        add(&tree, &mut adder, joblets.get(index), 1);
    }

    let stats = flushed_stats(&tree, &mut [&mut adder]);
    assert_eq!(stats.num_total_joblets, capacity);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, 0);

    for index in capacity..joblets.len() {
        add(&tree, &mut adder, joblets.get(index), 1);
    }

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, joblets.len());
    assert_eq!(stats.num_spilled_joblets, capacity);

    // A context of the other domain gets the residents and the spilled joblets.
    let mut contexts = [adder, MultiContext::with_subtree(&tree, 0)];
    let removed = remove_all(joblets.len(), || tree.try_remove(&mut contexts[1]));
    assert_eq!(removed.len(), joblets.len() as usize);
    assert_recovered(&tree, &mut contexts);

    // Every entry has to be within reach again.
    let [mut adder, mut taker] = contexts;

    for index in 0..capacity {
        add(&tree, &mut taker, joblets.get(index), 0);
    }

    let stats = flushed_stats(&tree, &mut [&mut taker]);
    assert_eq!(stats.num_spilled_joblets, 0);

    let removed = remove_all(capacity, || tree.try_remove(&mut adder));
    assert_eq!(removed.len(), capacity as usize);
}

fn evicts_and_spills_when_full_and_hands_every_joblet_back<S: MultiSettings>() {
    let tree = MultiTree::<S>::with_domains(&[2, 2]).unwrap();
    let capacity = tree.capacity();
    let joblets = Joblets::new(capacity * 4);
    let mut contexts = bind_all(&tree);
    let num_contexts = contexts.len();

    // Low work fills the tree, and the more important work after it evicts and spills.
    let priority_of = |index| if index < capacity { 3 } else { index % 3 };

    for index in 0..joblets.len() {
        let context = &mut contexts[index as usize % num_contexts];
        add(&tree, context, joblets.get(index), priority_of(index));
    }

    let stats = flushed_stats(&tree, &mut contexts.iter_mut().collect::<Vec<_>>());
    assert_eq!(stats.num_total_joblets, joblets.len());
    assert_ne!(stats.num_spilled_joblets, 0);
    assert_eq!(num_accounted_entries(&stats), capacity);

    // The contexts take turns, and a miss of one is up to the next one.
    let mut taker_indices = (0..num_contexts).cycle();
    let removed = remove_all(joblets.len(), || {
        let taker_index = taker_indices.next()?;
        tree.try_remove(&mut contexts[taker_index])
    });
    assert_eq!(removed.len(), joblets.len() as usize);

    let num_low = removed
        .into_iter()
        .filter(|&joblet| priority_of(joblets.index_of(joblet)) == 3)
        .count();
    assert_eq!(num_low, capacity as usize);

    assert_recovered(&tree, &mut contexts);
}

fn limits_a_masked_removal_to_the_domains_of_its_steal_mask<S: MultiSettings>() {
    let joblets = Joblets::new(3);
    let [own_joblet, neighbour_joblet, remote_joblet] = [0, 1, 2].map(|index| joblets.get(index));

    // Domain 0 has the subtrees 0 and 1, and domain 1 the subtrees 2 and 3.
    let tree = MultiTree::<S>::with_domains(&[2, 2]).unwrap();
    let mut taker = MultiContext::with_subtree(&tree, 0);
    let mut neighbour = MultiContext::with_subtree(&tree, 1);
    let mut remote = MultiContext::with_subtree(&tree, 2);

    let all_domains_mask = MultiTree::<S>::ALL_SUBTREES_MASK;

    // Tries again, because a masked removal misses when it clears a stale bit.
    let take = |taker: &mut MultiContext<'_, S>, steal_mask| {
        (0..4).find_map(|_| tree.try_remove_masked(taker, u32::MAX, steal_mask))
    };

    add(&tree, &mut neighbour, neighbour_joblet, 1);
    add(&tree, &mut remote, remote_joblet, 1);

    // Only the home subtree, then one domain, then the other one.
    assert_eq!(take(&mut taker, 0), None);
    assert_eq!(take(&mut taker, 1 << 0), Some(neighbour_joblet));
    assert_eq!(take(&mut taker, 1 << 0), None);
    assert_eq!(take(&mut taker, 1 << 1), Some(remote_joblet));
    assert_eq!(take(&mut taker, all_domains_mask), None);

    // The order of the priorities wins over the mask: less important work at home does not go first.
    add(&tree, &mut taker, own_joblet, 2);
    add(&tree, &mut remote, remote_joblet, 1);

    assert_eq!(take(&mut taker, 0), Some(remote_joblet));
    assert_eq!(take(&mut taker, 0), Some(own_joblet));

    // Without such work the mask holds. The miss clears the bit that the own joblet may have left.
    assert_eq!(tree.try_remove(&mut taker), None);
    add(&tree, &mut remote, remote_joblet, 1);
    assert_eq!(take(&mut taker, 1 << 0), None);
    assert_eq!(take(&mut taker, all_domains_mask), Some(remote_joblet));

    // The priority mask works as in a tree without domains.
    add(&tree, &mut neighbour, neighbour_joblet, 1);
    assert_eq!(
        tree.try_remove_masked(&mut taker, 1 << 2, all_domains_mask),
        None
    );
    assert_eq!(
        tree.try_remove_masked(&mut taker, 1 << 1, all_domains_mask),
        Some(neighbour_joblet)
    );
}

fn takes_spilled_work_in_a_masked_removal<S: MultiSettings>() {
    let tree = MultiTree::<S>::with_domains(&[2, 2]).unwrap();
    let joblets = Joblets::new(tree.capacity() * 2);
    let mut contexts = [3, 0].map(|index| MultiContext::with_subtree(&tree, index));

    for index in 0..joblets.len() {
        add(&tree, &mut contexts[0], joblets.get(index), 1);
    }
    assert_ne!(tree.stats().num_spilled_joblets, 0);

    let mut take_all = |num_joblets, steal_mask| {
        remove_all(num_joblets, || {
            tree.try_remove_masked(&mut contexts[1], 1 << 1, steal_mask)
        })
        .len() as u32
    };

    // The spilled joblets are in domain 1. Domain 0 alone gives its residents, and the spilled joblets that get their
    // entries. The residents of domain 1 stay.
    let num_entries_per_domain = 2 * MultiTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_removed = take_all(joblets.len(), 1 << 0);
    assert!(num_removed >= num_entries_per_domain);
    assert!(num_removed <= joblets.len() - num_entries_per_domain);

    let num_left = joblets.len() - num_removed;
    assert_eq!(take_all(num_left, 1 << 1), num_left);

    assert_recovered(&tree, &mut contexts);
}

fn answers_contains_below_across_domains<S: MultiSettings>() {
    let joblets = Joblets::new(1);
    let resident = joblets.get(0);
    let tree = MultiTree::<S>::with_domains(&[2, 3]).unwrap();
    let mut adder = MultiContext::with_subtree(&tree, 4);
    let mut taker = MultiContext::with_subtree(&tree, 0);

    assert!(!tree.contains_below(3));

    add(&tree, &mut adder, resident, 1);

    assert!(!tree.contains_below(0));
    assert!(!tree.contains_below(1));
    assert!(tree.contains_below(2));

    // A set bit may outlive its work until a removal misses.
    assert_eq!(tree.try_remove(&mut taker), Some(resident));
    assert_eq!(tree.try_remove(&mut taker), None);
    assert_eq!(tree.try_remove(&mut adder), None);
    assert!(!tree.contains_below(3));
}

fn raises_resident_and_spilled_joblets_with_boost_n<S: MultiSettings>() {
    let tree = MultiTree::<S>::with_domains(&[2, 3]).unwrap();
    let num_low = tree.capacity() * 2;
    let joblets = Joblets::new(num_low + 1);
    let urgent = joblets.get(num_low);
    let mut contexts = bind_all(&tree);
    let mut boost_context = BoostContext::new(&tree);

    // A boost only raises work that waits behind more important work.
    add(&tree, &mut contexts[0], urgent, 0);

    for index in 0..num_low {
        let context = &mut contexts[(index % 5) as usize];
        add(&tree, context, joblets.get(index), 3);
    }
    assert_ne!(tree.stats().num_spilled_joblets, 0);

    for _ in 0..256 {
        if tree.stats().num_joblets[3] == 0 {
            break;
        }

        tree.boost_n(&mut boost_context, num_low);
    }

    // A later boost can raise a joblet for the second time.
    let stats = tree.stats();
    assert_eq!(stats.num_joblets[0], 1);
    assert_eq!(stats.num_joblets[1] + stats.num_joblets[2], num_low);
    assert_eq!(stats.num_joblets[3], 0);
    assert_eq!(stats.num_total_joblets, num_low + 1);

    assert_eq!(tree.try_remove(&mut contexts[4]), Some(urgent));

    let removed = remove_all(num_low, || tree.try_remove(&mut contexts[2]));
    assert_eq!(removed.len(), num_low as usize);

    assert_recovered(&tree, &mut contexts);
}

fn walks_spilled_boost_cursor_across_domains_in_subtree_order<S: MultiSettings>() {
    // The subtrees where the joblets spill: 1 and 2 in domain 1, and 5 in domain 2. Domain 0 has none.
    const SPILLED_OWNERS: [u32; 6] = [1, 1, 2, 2, 5, 5];

    let tree = MultiTree::<S>::with_domains(&[1, 3, 4]).unwrap();
    let capacity = tree.capacity();
    let joblets = Joblets::new(capacity + SPILLED_OWNERS.len() as u32);
    let mut contexts = bind_all(&tree);
    let num_contexts = contexts.len();
    let mut boost_context = BoostContext::new(&tree);

    // Work at priority 0 fills every entry, so that the rest spills into the subtrees of their contexts.
    for index in 0..capacity {
        let context = &mut contexts[index as usize % num_contexts];
        add(&tree, context, joblets.get(index), 0);
    }

    for (index, owner) in (capacity..).zip(SPILLED_OWNERS) {
        let context = &mut contexts[owner as usize];
        add(&tree, context, joblets.get(index), 2);
    }
    assert_eq!(tree.stats().num_spilled_joblets, 6);

    // One joblet each from the subtrees 1, 2 and 5, and then from 1 again.
    for _ in 0..4 {
        assert_eq!(tree.boost_n(&mut boost_context, 1), 1);
    }

    let stats = tree.stats();
    assert_eq!(stats.num_joblets[1], 4);
    assert_eq!(stats.num_joblets[2], 2);

    // Once the work at priority 0 is gone, the spilled joblets are resident.
    let taker = &mut contexts[0];
    let mut take_all = |num_joblets, priority_mask| {
        remove_all(num_joblets, || {
            tree.try_remove_masked(taker, priority_mask, MultiTree::<S>::ALL_SUBTREES_MASK)
        })
    };
    assert_eq!(take_all(capacity, 1 << 0).len(), capacity as usize);

    let mut boosted_owners: Vec<_> = take_all(4, 1 << 1)
        .into_iter()
        .map(|joblet| SPILLED_OWNERS[(joblets.index_of(joblet) - capacity) as usize])
        .collect();
    boosted_owners.sort_unstable();
    assert_eq!(boosted_owners, [1, 1, 2, 5]);

    let removed = remove_all(2, || tree.try_remove(&mut contexts[0]));
    assert_eq!(removed.len(), 2);

    assert_recovered(&tree, &mut contexts);
}

fn serves_a_starved_priority_from_another_domain<S: MultiSettings>() {
    const NUM_URGENT: u32 = 200;

    let joblets = Joblets::new(400);
    let is_starved = |&joblet: &NonNull<Joblet>| joblets.index_of(joblet) >= NUM_URGENT;

    let tree = MultiTree::<S>::with_domains(&[2, 2]).unwrap();
    let mut taker = MultiContext::with_subtree(&tree, 0);
    let mut urgent_adder = MultiContext::with_subtree(&tree, 1);
    let mut starved_adder = MultiContext::with_subtree(&tree, 3);

    // Priority 1 in the domain of the taker, and priority 3, which every fourth removal serves, in the other one.
    for index in 0..joblets.len() {
        let (adder, priority) = if index < NUM_URGENT {
            (&mut urgent_adder, 1)
        } else {
            (&mut starved_adder, 3)
        };
        add(&tree, adder, joblets.get(index), priority);
    }

    let removed: Vec<_> = (0..100)
        .filter_map(|_| tree.try_remove(&mut taker))
        .collect();
    assert!(removed.iter().filter(|joblet| is_starved(joblet)).count() >= 20);

    // A steal mask without the other domain keeps the starved removals out of it.
    let removed_in_domain: Vec<_> = (0..40)
        .filter_map(|_| tree.try_remove_masked(&mut taker, u32::MAX, 1 << 0))
        .collect();
    assert!(!removed_in_domain.iter().any(is_starved));

    let num_left = joblets.len() - (removed.len() + removed_in_domain.len()) as u32;
    let removed = remove_all(num_left, || tree.try_remove(&mut taker));
    assert_eq!(removed.len(), num_left as usize);
}

fn keeps_the_tags<S>()
where
    S: TreeSettings<Topology = MultiDomain, Handle = JobletPtr, IdleWake = NoIdleWake>,
{
    let joblets = Joblets::new(300);
    let tree = MultiTree::<S>::with_domains(&[1, 3, 4]).unwrap();
    let mut adder = MultiContext::with_subtree(&tree, 6);
    let mut taker = MultiContext::with_subtree(&tree, 0);

    for index in 0..joblets.len() {
        let joblet = JobletPtr::new(joblets.get(index), index % 8);
        add(&tree, &mut adder, joblet, index % 4);
    }

    let removed = remove_all(joblets.len(), || tree.try_remove(&mut taker));
    assert_eq!(removed.len(), joblets.len() as usize);

    for joblet in removed {
        assert_eq!(joblet.tag(), joblets.index_of(joblet.joblet()) % 8);
    }
}

fn returns_the_idle_bit_of_a_domain_to_an_add<S>()
where
    S: TreeSettings<Topology = MultiDomain, Handle = NonNull<Joblet>, IdleWake = IdleWake>,
{
    let joblets = Joblets::new(1);
    let joblet = joblets.get(0);

    // Domain 0 has the subtrees 0 and 1, and domain 1 the subtrees 2, 3 and 4.
    let tree = MultiTree::<S>::with_domains(&[2, 3]).unwrap();
    let mut producer = MultiContext::with_subtree(&tree, 0);
    let mut near_worker = MultiContext::with_subtree(&tree, 1);
    let mut far_worker = MultiContext::with_subtree(&tree, 3);

    let claim = |idle_mask| tree.claim_idle_worker(idle_mask, 0, u64::MAX);

    assert_eq!(add(&tree, &mut producer, joblet, 0), IdleMask(0));
    assert_eq!(tree.try_remove(&mut producer), Some(joblet));

    // The mask holds the domain of the worker, and the claim returns its subtree, once.
    tree.announce_idle(&far_worker);
    assert_eq!(tree.try_remove(&mut far_worker), None);

    let idle_mask = add(&tree, &mut producer, joblet, 1);
    assert_eq!(idle_mask, IdleMask(1 << 1));
    assert_eq!(claim(idle_mask), Some(3));
    assert_eq!(claim(idle_mask), None);
    assert_eq!(tree.try_remove(&mut far_worker), Some(joblet));

    // The preferred domain goes first, and then any other one.
    tree.announce_idle(&near_worker);
    tree.announce_idle(&far_worker);

    let idle_mask = add(&tree, &mut producer, joblet, 1);
    assert_eq!(idle_mask, IdleMask(3));
    assert_eq!(tree.claim_idle_worker(idle_mask, 1 << 1, u64::MAX), Some(3));
    assert_eq!(tree.claim_idle_worker(idle_mask, 1 << 1, u64::MAX), Some(1));
    assert_eq!(claim(idle_mask), None);
    assert_eq!(tree.try_remove(&mut near_worker), Some(joblet));

    // A domain that is not eligible stays idle, even when it is preferred.
    tree.announce_idle(&near_worker);
    tree.announce_idle(&far_worker);

    let idle_mask = add(&tree, &mut producer, joblet, 1);
    assert_eq!(idle_mask, IdleMask(3));
    assert_eq!(tree.claim_idle_worker(idle_mask, 1 << 0, 1 << 1), Some(3));
    assert_eq!(tree.claim_idle_worker(idle_mask, 1 << 0, 1 << 1), None);
    assert_eq!(tree.claim_idle_worker(idle_mask, 1 << 0, 1 << 0), Some(1));
    assert_eq!(claim(idle_mask), None);
    assert_eq!(tree.try_remove(&mut near_worker), Some(joblet));

    // A cancel leaves the bit of the domain, and the next claim clears it.
    tree.announce_idle(&far_worker);
    assert!(tree.cancel_idle(&far_worker));
    assert!(!tree.cancel_idle(&far_worker));

    assert_eq!(claim(tree.idle_mask()), None);
    assert_eq!(tree.idle_mask(), IdleMask(0));
}

/// A small xorshift generator: the test only needs a mix that repeats.
struct Random(u64);

impl Random {
    /// Returns a number below `bound`.
    const fn below(&mut self, bound: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 32) % bound as u64) as u32
    }
}

/// A removal that overlaps no other call must find a joblet whenever there is one.
///
/// The contexts leave stale bits behind in the home domain, so the walk has to look at every set bit of the top.
fn misses_no_work_when_no_other_call_runs<S: MultiSettings>() {
    const NUM_CONTEXTS: u32 = 7;
    const NUM_STEPS: u32 = 200_000;

    let tree = MultiTree::<S>::with_domains(&[2, 3]).unwrap();
    let capacity = tree.capacity();
    let joblets = Joblets::new(capacity + capacity / 4);
    let mut contexts: Vec<_> = (0..NUM_CONTEXTS)
        .map(|context_index| MultiContext::with_subtree(&tree, context_index % 5))
        .collect();

    let mut random = Random(5);
    let mut free_joblets: Vec<_> = (0..joblets.len()).collect();
    let mut missed_steps = Vec::new();

    // The tree fills up to a random target, and drains down to nothing: often a few joblets, and sometimes all.
    let mut is_filling = true;
    let mut target = 1;

    for step in 0..NUM_STEPS {
        let num_in_tree = joblets.len() - free_joblets.len() as u32;

        if num_in_tree >= target {
            is_filling = false;
        } else if num_in_tree == 0 {
            is_filling = true;
            target = match random.below(8) {
                0 => joblets.len(),
                1..4 => 1 + random.below(4),
                _ => 1 + random.below(capacity),
            };
        }

        let context = &mut contexts[random.below(NUM_CONTEXTS) as usize];
        let is_add = (random.below(4) != 0) == is_filling;

        if is_add && let Some(index) = free_joblets.pop() {
            let priority = random.below(NUM_PRIORITIES as u32);
            add(&tree, context, joblets.get(index), priority);
        } else if let Some(joblet) = tree.try_remove(context) {
            free_joblets.push(joblets.index_of(joblet));
        } else if num_in_tree != 0 {
            missed_steps.push(step);
        }
    }

    for context in &mut contexts {
        while let Some(joblet) = tree.try_remove(context) {
            free_joblets.push(joblets.index_of(joblet));
        }
    }

    assert_eq!(missed_steps, []);
    assert_eq!(free_joblets.len(), joblets.len() as usize);
    assert_recovered(&tree, &mut contexts);
}

/// The state that the threads of a stress test share.
struct Stress<'a, S: MultiSettings> {
    tree: &'a MultiTree<S>,
    joblets: &'a Joblets,
    num_threads: u32,
    num_steal_domains: u32,
    num_ready: AtomicU32,
    num_removed: AtomicU32,
    /// A thread found nothing for too long, or panicked. The others stop as well.
    is_stuck: AtomicBool,
}

impl<S: MultiSettings> Stress<'_, S> {
    /// Adds the share of a thread, with a removal after every third add, and helps to drain the tree.
    ///
    /// Returns the indices of the joblets that this thread removed.
    fn work(&self, thread_index: u32, context: &mut MultiContext<'_, S>) -> Vec<u32> {
        let _stop_on_panic = StopOnPanic(&self.is_stuck);
        let num_adds = self.joblets.len() / self.num_threads;
        let mut removed = Vec::new();

        self.num_ready.fetch_add(1, Ordering::SeqCst);
        while self.num_ready.load(Ordering::SeqCst) != self.num_threads {
            std::thread::yield_now();
        }

        for index in 0..num_adds {
            let joblet = self.joblets.get(thread_index * num_adds + index);
            add(self.tree, context, joblet, index % NUM_PRIORITIES as u32);

            if index.is_multiple_of(3) {
                removed.extend(self.take(self.remove(thread_index, context)));
            }
        }

        // Without a mask, so that every thread can reach every domain. A limit in time and not in misses: with more
        // threads than cores, the thread that holds the last joblet can wait for its turn a while.
        let mut first_miss = None;

        while self.num_removed.load(Ordering::Relaxed) != self.joblets.len()
            && !self.is_stuck.load(Ordering::Relaxed)
        {
            if let Some(index) = self.take(self.tree.try_remove(context)) {
                removed.push(index);
                first_miss = None;
                continue;
            }

            if first_miss.get_or_insert_with(Instant::now).elapsed() > Duration::from_secs(2) {
                self.is_stuck.store(true, Ordering::Relaxed);
            }

            std::thread::yield_now();
        }

        removed
    }

    /// The odd threads steal from one domain only, so that masked walks take part in the race.
    fn remove(
        &self,
        thread_index: u32,
        context: &mut MultiContext<'_, S>,
    ) -> Option<NonNull<Joblet>> {
        if thread_index.is_multiple_of(2) {
            self.tree.try_remove(context)
        } else {
            let steal_mask = 1 << (thread_index % self.num_steal_domains);
            self.tree.try_remove_masked(context, u32::MAX, steal_mask)
        }
    }

    /// Counts a removed joblet, and returns its index.
    fn take(&self, joblet: Option<NonNull<Joblet>>) -> Option<u32> {
        let index = self.joblets.index_of(joblet?);
        self.num_removed.fetch_add(1, Ordering::Relaxed);
        Some(index)
    }
}

/// Sets the flag when the thread that holds it panics, so that the others stop to wait for its removals.
struct StopOnPanic<'a>(&'a AtomicBool);

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// Lets threads add and remove past the capacity of the tree, and checks that neither work nor a free entry got lost.
///
/// Thread N binds to the subtree 2 * N, modulo their number. With as many threads as subtrees or fewer, and an even
/// number of subtrees, two threads race on every even subtree, and nobody owns the odd ones: no drain of a home subtree
/// makes up there for a bit that got lost in a domain or at the top.
fn check_concurrent_adds_and_removals_strand_nothing<S: MultiSettings>(
    tree: &MultiTree<S>,
    num_threads: u32,
    num_joblets_per_thread: u32,
    num_steal_domains: u32,
    refill_subtree_indices: [u32; 2],
) {
    let capacity = tree.capacity();
    let joblets = Joblets::new(num_threads * num_joblets_per_thread);

    let mut contexts: Vec<_> = (0..num_threads)
        .map(|index| MultiContext::with_subtree(tree, index * 2 % tree.num_subtrees()))
        .collect();

    let stress = Stress {
        tree,
        joblets: &joblets,
        num_threads,
        num_steal_domains,
        num_ready: AtomicU32::new(0),
        num_removed: AtomicU32::new(0),
        is_stuck: AtomicBool::new(false),
    };

    let mut removed = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..)
            .zip(&mut contexts)
            .map(|(thread_index, context)| {
                let stress = &stress;
                scope.spawn(move || stress.work(thread_index, context))
            })
            .collect();

        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>()
    });

    assert!(
        !stress.is_stuck.into_inner(),
        "work is left that nobody finds"
    );

    removed.sort_unstable();
    assert!(
        removed.into_iter().eq(0..joblets.len()),
        "every joblet comes back once"
    );

    assert_recovered(tree, &mut contexts);

    // The statistics count entries whose subtree or domain lost its free bit, but no add finds them: a refill by one
    // context spills then. It takes contexts of two domains, because one never looks at the top bit of its own.
    for refill_subtree_index in refill_subtree_indices {
        let mut refiller = MultiContext::with_subtree(tree, refill_subtree_index);

        for index in 0..capacity {
            add(tree, &mut refiller, joblets.get(index), 0);
        }

        let stats = flushed_stats(tree, &mut [&mut refiller]);
        assert_eq!(
            stats.num_spilled_joblets, 0,
            "refill from subtree {refill_subtree_index}"
        );
        assert_eq!(stats.num_total_joblets, capacity);

        let removed = remove_all(capacity, || tree.try_remove(&mut refiller));
        assert_eq!(removed.len(), capacity as usize);
    }
}

fn strands_no_work_and_no_free_entry_under_concurrent_adds_and_removals<S: MultiSettings>() {
    const NUM_THREADS: u32 = 8;
    // The 200 rounds of the C++ test take over half a minute in a debug build.
    const NUM_ROUNDS: usize = if cfg!(debug_assertions) { 40 } else { 200 };

    // With one subtree per domain, every publish and every clear of a subtree also goes to the top.
    let layouts: [&[u32]; 2] = [&[3, 1, 5], &[1; 8]];

    // A new tree every round, so that a lost bit fails the round that lost it.
    for domain_sizes in layouts.into_iter().cycle().take(NUM_ROUNDS) {
        let tree = MultiTree::<S>::with_domains(domain_sizes).unwrap();

        check_concurrent_adds_and_removals_strand_nothing(
            &tree,
            NUM_THREADS,
            tree.capacity() * 8,
            3,
            [3, 0],
        );
    }
}

/// More threads and subtrees than a tree of one domain can have: with a full domain, with even ones, and with as many
/// domains as the top mask holds.
fn strands_no_work_and_no_free_entry_with_more_than_64_threads<S: MultiSettings>() {
    const NUM_THREADS: u32 = 72;
    // The 30 rounds of the C++ test take about 20 seconds in a debug build. A multiple of the three layouts.
    const NUM_ROUNDS: usize = if cfg!(debug_assertions) { 9 } else { 30 };

    let mut top_layout = [1; 64];
    top_layout[63] = 9;

    let layouts: [&[u32]; 3] = [&[64, 8], &[16, 16, 16, 16, 8], &top_layout];

    for domain_sizes in layouts.into_iter().cycle().take(NUM_ROUNDS) {
        let tree = MultiTree::<S>::with_domains(domain_sizes).unwrap();
        assert_eq!(tree.num_subtrees(), NUM_THREADS);

        check_concurrent_adds_and_removals_strand_nothing(
            &tree,
            NUM_THREADS,
            MultiTree::<S>::NUM_JOBLETS_PER_SUBTREE * 8,
            tree.num_domains(),
            [71, 0],
        );
    }
}
