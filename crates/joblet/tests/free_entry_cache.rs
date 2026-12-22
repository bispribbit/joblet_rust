// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_tree_free_entry_cache.cpp`.
//!
//! Every test case is ported. The two that depend on the release cache, "does not spend a stolen entry on an add" with it
//! and "hands a stolen entry straight back" without it, are one test here that follows the setting.
//!
//! A context caches a batch of free entries of its own subtree, so that not every add and removal has to write the free
//! masks of the tree. The statistics do not count the free entries that a context holds, which is how these tests see
//! its caches.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::missing_assert_message,
    clippy::unwrap_used,
    reason = "generic test bodies, like the #[test] functions that these lints leave alone: a panic fails the test"
)]

mod common;

use common::{
    Joblets, TestContext, TestSettings, TestTree, add, add_batch, add_range, assert_full,
    drain_and_count, flushed_stats, num_accounted_entries, variant_tests,
};
use joblet::Priority;

variant_tests! {
    add_spends_its_cached_entries_first,
    stolen_entries_are_not_spent_on_an_add,
    spilled_work_goes_before_the_cache,
    batch_add_spends_its_cached_entries_first,
    fills_a_subtree_exactly,
    does_not_spill_while_the_context_holds_entries,
}

fn add_spends_its_cached_entries_first<S: TestSettings>() {
    let joblets = Joblets::new(2);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // The first add fills the empty cache from one leaf and uses one of the entries, so the free entries of the tree
    // drop by the whole batch. The second add uses an entry of the cache, and changes nothing.
    for index in 0..2 {
        add_range(
            &tree,
            &mut context,
            &joblets,
            index..index + 1,
            Priority::Normal,
        );

        let stats = tree.stats();
        assert_eq!(stats.num_total_joblets, index + 1);
        assert_eq!(
            stats.num_free_entries,
            tree.capacity() - TestTree::<S>::NUM_CACHED_FREE_ENTRIES
        );
    }

    // A flush returns the unused entries, so that the accounting balances.
    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_free_entries, tree.capacity() - 2);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    assert_eq!(drain_and_count(&tree, &mut context), 2);
}

/// A stolen entry goes into the release cache, which may hold a leaf of another subtree. It must never move to the add
/// cache, or later adds would publish their work in that subtree.
///
/// Without a release cache, a removal only caches entries of the leaf that the add cache holds, so a steal returns
/// every entry to the tree at once.
fn stolen_entries_are_not_spent_on_an_add<S: TestSettings>() {
    let num_stolen = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_stolen + 1);
    let tree = TestTree::<S>::new(2).unwrap();
    // Each context asks for its subtree, so that it is certain who owns what.
    let mut thief = TestContext::with_subtree(&tree, 0);
    let mut owner = TestContext::with_subtree(&tree, 1);

    add_range(&tree, &mut owner, &joblets, 0..num_stolen, Priority::Normal);

    // From here on, only the thief can hold an entry.
    owner.flush();
    assert_eq!(drain_and_count(&tree, &mut thief), num_stolen);

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 0);

    if S::FREE_ENTRY_RELEASE_CACHE {
        // Every stolen entry is from subtree 1, so the thief holds them in its release cache.
        assert!(stats.num_free_entries < tree.capacity());

        // This add has to take a batch from its own subtree, rather than use a stolen entry.
        let own_joblet = joblets.get(num_stolen);
        add(&tree, &mut thief, own_joblet, Priority::Normal.into());

        let num_free_before_add = stats.num_free_entries;
        let stats = tree.stats();
        assert_eq!(stats.num_total_joblets, 1);
        assert_eq!(
            stats.num_free_entries,
            num_free_before_add - TestTree::<S>::NUM_CACHED_FREE_ENTRIES
        );

        assert_eq!(tree.try_remove(&mut thief), Some(own_joblet));
        // Returns the entries of both caches to their subtrees.
        thief.flush();
    }

    // Without the release cache, the entries are back without a flush: the thief added nothing, so it caches no leaf.
    let stats = tree.stats();
    assert_eq!(stats.num_free_entries, tree.capacity());
    assert_eq!(num_accounted_entries(&stats), tree.capacity());
}

/// A spilled joblet goes before the cache: a removal offers the entry that it frees to spilled work first, and an add
/// does not fill the cache while work is spilled.
fn spilled_work_goes_before_the_cache<S: TestSettings>() {
    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_resident + 1);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // One subtree and one priority: there is nothing to borrow and nothing to evict.
    add_range(
        &tree,
        &mut context,
        &joblets,
        0..num_resident + 1,
        Priority::Normal,
    );

    let stats = tree.stats();
    assert_eq!(stats.num_spilled_joblets, 1);
    assert_eq!(stats.num_free_entries, 0);

    // The spilled joblet gets the entry of the removed one, and the cache gets nothing.
    assert!(tree.try_remove(&mut context).is_some());

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, num_resident);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, 0);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    assert_eq!(drain_and_count(&tree, &mut context), num_resident);
}

/// A batch uses the cached entries before it reserves any from the tree, so that a thread never spills while it holds
/// free entries.
fn batch_add_spends_its_cached_entries_first<S: TestSettings>() {
    const NUM_BATCH_JOBLETS: u32 = 3;

    const {
        assert!(
            NUM_BATCH_JOBLETS < TestTree::<S>::NUM_CACHED_FREE_ENTRIES,
            "the batch has to fit in what the first add leaves in the cache"
        );
    }

    let joblets = Joblets::new(NUM_BATCH_JOBLETS + 1);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    let num_free_after_refill = tree.capacity() - TestTree::<S>::NUM_CACHED_FREE_ENTRIES;

    // A single add fills the cache of the context.
    add(
        &tree,
        &mut context,
        joblets.get(NUM_BATCH_JOBLETS),
        Priority::Normal.into(),
    );
    assert_eq!(tree.stats().num_free_entries, num_free_after_refill);

    // The batch fits in the cached entries, so the free entries of the tree stay the same.
    let batch = joblets.pointers(0..NUM_BATCH_JOBLETS);
    add_batch(&tree, &mut context, &batch, Priority::Normal.into());

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, NUM_BATCH_JOBLETS + 1);
    assert_eq!(stats.num_free_entries, num_free_after_refill);

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(
        stats.num_free_entries,
        tree.capacity() - (NUM_BATCH_JOBLETS + 1)
    );
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    assert_eq!(drain_and_count(&tree, &mut context), NUM_BATCH_JOBLETS + 1);
}

/// A refill must not take entries that the adds cannot use: as many adds as the subtree has entries must empty the
/// cache and fill the subtree, without a spill.
fn fills_a_subtree_exactly<S: TestSettings>() {
    let num_joblets = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_joblets);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    add_range(
        &tree,
        &mut context,
        &joblets,
        0..num_joblets,
        Priority::Normal,
    );

    // Without a flush: nothing is left in the cache.
    assert_full(&tree, 0);

    assert_eq!(drain_and_count(&tree, &mut context), num_joblets);
}

/// A single add must not spill while its context holds free entries of the same subtree, even when the rest of the tree
/// is full. An add with an empty add cache takes over the entries of the release cache before it looks for spilled
/// work.
fn does_not_spill_while_the_context_holds_entries<S: TestSettings>() {
    const NUM_WARM_UP_JOBLETS: u32 = 2048;

    // Without the release cache, the drain below leaves nothing in the hands of the context.
    if !S::FREE_ENTRY_RELEASE_CACHE {
        return;
    }

    let num_fill_joblets = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_fill_joblets + 1);
    let tree = TestTree::<S>::new(1).unwrap();

    // Both share the subtree: one fills it while the other holds some of its entries.
    let mut filler = TestContext::with_subtree(&tree, 0);
    let mut drainer = TestContext::with_subtree(&tree, 0);

    // Fill and drain, so that the drainer ends with entries of its own subtree in its release cache.
    add_range(
        &tree,
        &mut filler,
        &joblets,
        0..NUM_WARM_UP_JOBLETS,
        Priority::Normal,
    );
    filler.flush();

    assert_eq!(drain_and_count(&tree, &mut drainer), NUM_WARM_UP_JOBLETS);
    assert_ne!(tree.stats().num_free_entries, tree.capacity());

    // Take every entry that is left in the tree, and spill the rest.
    add_range(
        &tree,
        &mut filler,
        &joblets,
        0..num_fill_joblets,
        Priority::Normal,
    );

    let num_spilled = tree.stats().num_spilled_joblets;
    assert_ne!(num_spilled, 0);

    // The drainer has to use one of the entries that it holds, instead of spilling.
    add_range(
        &tree,
        &mut drainer,
        &joblets,
        num_fill_joblets..num_fill_joblets + 1,
        Priority::Normal,
    );
    assert_eq!(tree.stats().num_spilled_joblets, num_spilled);

    drain_and_count(&tree, &mut drainer);
    drain_and_count(&tree, &mut filler);
}
