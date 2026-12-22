// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_tree.cpp`.
//!
//! Not ported, because a tree of no subtrees does not exist here: the constructors return `None` instead.
//!  * "tree add/remove with no subtrees": no context can be bound to such a tree, and there are no unbound contexts.
//!  * The parts of the other tests that use such a tree, `is_valid`, a null buffer, or `destroy(nullptr)`.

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
use core::ptr;

use common::{
    Defaults, Joblets, TestContext, TestSettings, TestTree, add, assert_each_removed_once, drain,
    num_accounted_entries, variant_tests,
};
use joblet::{FALSE_SHARING_SIZE, Priority, Tree};
use parking_lot::Mutex;

variant_tests! {
    tree_has_subtrees_or_does_not_exist,
    builds_in_a_buffer_of_the_caller,
    builds_in_static_storage,
    builds_on_the_heap,
    add_and_remove_single_threaded,
    two_trees_are_independent,
}

/// Adds one joblet, and checks that the tree counts it and returns it.
fn add_and_remove_one<S: TestSettings>(
    tree: &TestTree<S>,
    context: &mut TestContext<'_, S>,
    joblets: &Joblets,
    priority: Priority,
) {
    add(tree, context, joblets.get(0), priority.into());

    let stats = tree.stats();
    assert_eq!(stats.num_total_joblets, 1);
    assert_eq!(stats.num_joblets[priority as usize], 1);
    assert_eq!(tree.try_remove(context), Some(joblets.get(0)));
}

fn tree_has_subtrees_or_does_not_exist<S: TestSettings>() {
    assert!(TestTree::<S>::new(0).is_none());

    let tree = TestTree::<S>::new(2).unwrap();
    let context = TestContext::new(&tree);

    assert_eq!(tree.num_subtrees(), 2);
    assert!(ptr::eq(context.tree(), &raw const tree));

    let stats = tree.stats();
    assert_eq!(stats.num_subtrees, 2);
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_joblets, [0; _]);
}

/// `Tree::new_in` builds a tree in memory of the caller, without an allocator. The buffer holds the tree object at its
/// start, and the arrays of the subtrees right after it.
fn builds_in_a_buffer_of_the_caller<S: TestSettings>() {
    const NUM_SUBTREES: u32 = 2;

    let alignment = TestTree::<S>::BUFFER_ALIGNMENT;
    let size = TestTree::<S>::size_in(NUM_SUBTREES);

    // The arrays grow with the subtrees, and are padded to whole lines.
    assert!(size > TestTree::<S>::size_in(1));
    assert_eq!(TestTree::<S>::size_in(1) % alignment, 0);

    // A pattern that is not 0, so that a read of memory that the tree did not initialize shows in the statistics.
    // There is room to shift the buffer, so that the shifted one fails for its alignment alone.
    let mut storage = vec![MaybeUninit::new(0xCD_u8); size + 2 * alignment];
    let start = storage.as_ptr().align_offset(alignment);
    let buffer = &mut storage[start..];
    let buffer_address = buffer.as_ptr().addr();

    assert!(TestTree::<S>::new_in(&mut buffer[1..=size], NUM_SUBTREES).is_none());
    assert!(TestTree::<S>::new_in(&mut buffer[..size - 1], NUM_SUBTREES).is_none());
    assert!(TestTree::<S>::new_in(&mut [], NUM_SUBTREES).is_none());
    assert!(TestTree::<S>::new_in(&mut buffer[..size], 0).is_none());

    let joblets = Joblets::new(1);

    {
        let tree = TestTree::<S>::new_in(&mut buffer[..size], NUM_SUBTREES).unwrap();
        assert_eq!(ptr::from_ref(&*tree).addr(), buffer_address);

        let stats = tree.stats();
        assert_eq!(stats.num_subtrees, NUM_SUBTREES);
        assert_eq!(stats.num_total_joblets, 0);
        assert_eq!(num_accounted_entries(&stats), tree.capacity());

        let mut context = TestContext::new(&tree);
        add_and_remove_one(&tree, &mut context, &joblets, Priority::Normal);
    }

    // A smaller tree in the same buffer starts from scratch, and keeps nothing of the old one.
    let tree = TestTree::<S>::new_in(&mut buffer[..size], 1).unwrap();

    let stats = tree.stats();
    assert_eq!(stats.num_subtrees, 1);
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(num_accounted_entries(&stats), tree.capacity());

    let mut context = TestContext::new(&tree);
    add_and_remove_one(&tree, &mut context, &joblets, Priority::High);
}

#[expect(
    clippy::significant_drop_tightening,
    reason = "the tree lives in the buffer behind the lock"
)]
fn builds_in_static_storage<S: TestSettings>() {
    // `size_in` is a `const fn`, so that a caller can size a static buffer at compile time. Only `size_in` as a
    // constant makes this compile. The flipped settings do not change the size.
    const SIZE: usize = Tree::<{ common::NUM_PRIORITIES }, Defaults>::size_in(1);

    // Aligned for every target.
    #[repr(align(256))]
    struct Buffer([MaybeUninit<u8>; SIZE]);

    const { assert!(align_of::<Buffer>() >= FALSE_SHARING_SIZE) };

    static BUFFER: Mutex<Buffer> = Mutex::new(Buffer([MaybeUninit::uninit(); SIZE]));

    assert_eq!(SIZE, TestTree::<S>::size_in(1));

    let joblets = Joblets::new(1);
    let mut buffer = BUFFER.lock();
    let tree = TestTree::<S>::new_in(&mut buffer.0, 1).unwrap();
    let mut context = TestContext::new(&tree);

    add_and_remove_one(&tree, &mut context, &joblets, Priority::Low);
}

/// A boxed tree has the alignment of the tree, `FALSE_SHARING_SIZE`, and its arrays are an allocation of their own,
/// which it frees when it is dropped.
fn builds_on_the_heap<S: TestSettings>() {
    let joblets = Joblets::new(1);
    let tree = Box::new(TestTree::<S>::new(2).unwrap());

    assert!(ptr::from_ref(&*tree).is_aligned());
    assert_eq!(align_of::<TestTree<S>>(), FALSE_SHARING_SIZE);
    assert_eq!(tree.stats().num_subtrees, 2);

    let mut context = TestContext::new(&tree);
    add_and_remove_one(&tree, &mut context, &joblets, Priority::Normal);
}

fn add_and_remove_single_threaded<S: TestSettings>() {
    // The last one goes back to the first priority, so that one priority holds two.
    const PRIORITIES: [Priority; 5] = [
        Priority::Realtime,
        Priority::High,
        Priority::Normal,
        Priority::Low,
        Priority::Realtime,
    ];

    let joblets = Joblets::new(PRIORITIES.len() as u32);
    let tree = TestTree::<S>::new(2).unwrap();
    let mut context = TestContext::new(&tree);

    let check_stats = |num_joblets: [u32; common::NUM_PRIORITIES]| {
        let stats = tree.stats();
        assert_eq!(stats.num_subtrees, 2);
        assert_eq!(stats.num_total_joblets, num_joblets.iter().sum::<u32>());
        assert_eq!(stats.num_joblets, num_joblets);
    };

    let mut num_joblets = [0; _];
    check_stats(num_joblets);

    for (index, priority) in (0..).zip(PRIORITIES) {
        add(&tree, &mut context, joblets.get(index), priority.into());
        num_joblets[priority as usize] += 1;
        check_stats(num_joblets);
    }

    let mut removed = Vec::new();

    // The removals return the joblets in strict priority order, from realtime down to low.
    for priority in [0, 0, 1, 2, 3] {
        let joblet = tree.try_remove(&mut context).unwrap();
        removed.push(joblets.index_of(joblet));
        num_joblets[priority] -= 1;
        check_stats(num_joblets);
    }

    // The two realtime joblets come first, in any order.
    removed[..2].sort_unstable();
    assert_eq!(removed, [0, 4, 1, 2, 3]);

    assert_eq!(tree.try_remove(&mut context), None);
    check_stats([0; _]);
}

/// Two trees share no memory, no count of contexts and no work masks.
fn two_trees_are_independent<S: TestSettings>() {
    const NUM_JOBLETS_PER_TREE: u32 = 8;

    let first_joblets = Joblets::new(NUM_JOBLETS_PER_TREE);
    let second_joblets = Joblets::new(NUM_JOBLETS_PER_TREE);

    // With different numbers of subtrees, to tell them apart.
    let first_tree = TestTree::<S>::new(1).unwrap();
    let second_tree = TestTree::<S>::new(2).unwrap();

    let mut first_context = TestContext::new(&first_tree);
    let mut second_context = TestContext::new(&second_tree);

    // Each tree counts its own contexts.
    assert_eq!(first_context.subtree_index(), 0);
    assert_eq!(second_context.subtree_index(), 0);

    // The adds alternate between the trees, so that a mask that leaks into the other tree shows in the statistics.
    for index in 0..NUM_JOBLETS_PER_TREE {
        add(
            &first_tree,
            &mut first_context,
            first_joblets.get(index),
            Priority::Normal.into(),
        );
        add(
            &second_tree,
            &mut second_context,
            second_joblets.get(index),
            Priority::High.into(),
        );
    }

    let first_stats = first_tree.stats();
    assert_eq!(first_stats.num_subtrees, 1);
    assert_eq!(first_stats.num_total_joblets, NUM_JOBLETS_PER_TREE);
    assert_eq!(first_stats.num_joblets, [0, 0, NUM_JOBLETS_PER_TREE, 0]);

    let second_stats = second_tree.stats();
    assert_eq!(second_stats.num_subtrees, 2);
    assert_eq!(second_stats.num_total_joblets, NUM_JOBLETS_PER_TREE);
    assert_eq!(second_stats.num_joblets, [0, NUM_JOBLETS_PER_TREE, 0, 0]);

    // Empties the first tree, while the second one keeps all its joblets. `index_of` panics for the joblet of the other
    // tree.
    let removed = drain(&first_tree, &mut first_context, &first_joblets);
    assert_each_removed_once(removed, 0..NUM_JOBLETS_PER_TREE);
    assert_eq!(first_tree.stats().num_total_joblets, 0);
    assert_eq!(second_tree.stats().num_total_joblets, NUM_JOBLETS_PER_TREE);

    // Without the first tree, the second one still has its memory and its work.
    drop(first_context);
    drop(first_tree);

    assert_eq!(second_tree.stats().num_total_joblets, NUM_JOBLETS_PER_TREE);
    let removed = drain(&second_tree, &mut second_context, &second_joblets);
    assert_each_removed_once(removed, 0..NUM_JOBLETS_PER_TREE);
}
