//! Port of `tests/sources/test_joblet_tree_free_entry_cache.cpp`.
//!
//! Every test case is ported. The two that depend on the release cache, "does not spend a stolen entry on an add" with it
//! and "hands a stolen entry straight back" without it, are one test here that follows the setting.
//!
//! The statistics do not count the free entries that a context holds, which is how these tests see its caches.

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
    Joblets, TestContext, TestSettings, TestTree, add, add_batch, flushed_stats,
    num_accounted_entries, variant_tests,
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

fn add_range<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
    indices: core::ops::Range<u32>,
) {
    for index in indices {
        add(tree, context, joblets.get(index), Priority::Normal.into());
    }
}

/// Removes joblets until the first miss and returns how many there were.
fn drain<S: TestSettings>(tree: &TestTree<S>, context: &mut TestContext<'_, S>) -> u32 {
    core::iter::from_fn(|| tree.try_remove(context)).count() as u32
}

fn add_spends_its_cached_entries_first<S: TestSettings>() {
    let joblets = Joblets::new(2);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // The first add takes a batch of entries, and the second one uses the next of them.
    for index in 0..2 {
        add_range(&tree, &mut context, &joblets, index..index + 1);

        let stats = tree.stats();
        assert_eq!(stats.num_total_joblets, index + 1);
        assert_eq!(
            stats.num_free_entries,
            tree.capacity() - TestTree::<S>::NUM_CACHED_FREE_ENTRIES
        );
    }

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_free_entries, tree.capacity() - 2);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    assert_eq!(drain(&tree, &mut context), 2);
}

/// An add with an entry of another subtree would publish work there, so stolen entries stay out of the add cache.
fn stolen_entries_are_not_spent_on_an_add<S: TestSettings>() {
    let num_stolen = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_stolen + 1);
    let tree = TestTree::<S>::new(2).unwrap();
    let mut thief = TestContext::with_subtree(&tree, 0);
    let mut owner = TestContext::with_subtree(&tree, 1);

    add_range(&tree, &mut owner, &joblets, 0..num_stolen);

    // From here on, only the thief can hold an entry.
    owner.flush();
    assert_eq!(drain(&tree, &mut thief), num_stolen);

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 0);

    if S::FREE_ENTRY_RELEASE_CACHE {
        assert!(stats.num_free_entries < tree.capacity());

        // This add has to take a batch from its own subtree.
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
        thief.flush();
    }

    // Without the release cache, the entries are back without a flush: the thief added nothing, so it caches no leaf.
    let stats = tree.stats();
    assert_eq!(stats.num_free_entries, tree.capacity());
    assert_eq!(num_accounted_entries(&stats), tree.capacity());
}

fn spilled_work_goes_before_the_cache<S: TestSettings>() {
    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_resident + 1);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // One subtree and one priority: there is nothing to borrow and nothing to evict.
    add_range(&tree, &mut context, &joblets, 0..num_resident + 1);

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

    assert_eq!(drain(&tree, &mut context), num_resident);
}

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

    add(
        &tree,
        &mut context,
        joblets.get(NUM_BATCH_JOBLETS),
        Priority::Normal.into(),
    );
    assert_eq!(tree.stats().num_free_entries, num_free_after_refill);

    let batch: Vec<_> = (0..NUM_BATCH_JOBLETS)
        .map(|index| joblets.get(index))
        .collect();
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

    assert_eq!(drain(&tree, &mut context), NUM_BATCH_JOBLETS + 1);
}

/// A refill must not take entries that the adds cannot use.
fn fills_a_subtree_exactly<S: TestSettings>() {
    let num_joblets = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    let joblets = Joblets::new(num_joblets);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    add_range(&tree, &mut context, &joblets, 0..num_joblets);

    // Without a flush: nothing is left in the cache.
    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, num_joblets);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, 0);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    assert_eq!(drain(&tree, &mut context), num_joblets);
}

/// The entries that a removal released are good for an add in the same subtree, even when the rest of the tree is full.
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

    add_range(&tree, &mut filler, &joblets, 0..NUM_WARM_UP_JOBLETS);
    filler.flush();

    assert_eq!(drain(&tree, &mut drainer), NUM_WARM_UP_JOBLETS);
    assert_ne!(tree.stats().num_free_entries, tree.capacity());

    add_range(&tree, &mut filler, &joblets, 0..num_fill_joblets);

    let num_spilled = tree.stats().num_spilled_joblets;
    assert_ne!(num_spilled, 0);

    add_range(
        &tree,
        &mut drainer,
        &joblets,
        num_fill_joblets..num_fill_joblets + 1,
    );
    assert_eq!(tree.stats().num_spilled_joblets, num_spilled);

    drain(&tree, &mut drainer);
    drain(&tree, &mut filler);
}
