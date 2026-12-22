// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_assert.cpp` and of the ideas of `tests/assert_modes`: which misuse a panic catches,
//! in every build or with the assert checks only.
//!
//! Not ported:
//!  * The abort, throw and custom handlers of `JOBLET_ASSERT`, and its formatted messages: a failed check is a panic, and
//!    `panic = "abort"` or a panic hook replaces them.
//!  * "stripped assert must not evaluate its expression": the macro is private to the crate.
//!  * The unbound contexts of `test_assert_throw.cpp`: a context is always bound. A context of another tree takes their
//!    place.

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

use core::panic::AssertUnwindSafe;
use core::ptr::NonNull;
use std::panic::catch_unwind;

use common::{
    Joblets, NUM_PRIORITIES, TestContext, TestSettings, TestTree, add, add_batch, add_range,
    catches_foreign_contexts, variant_tests,
};
use joblet::{HAS_ASSERT_CHECKS, Joblet, JobletPtr, MAX_TAG, Priority, ThreadContext};

const FOREIGN_CONTEXT: &str = "the context is not bound to this tree";
const PRIORITY_OUT_OF_RANGE: &str = "priority out of range";
const ALREADY_ADDED: &str = "a joblet that was added is already in a tree, or was freed";
const NOT_EMPTY: &str = "a joblet is still in the tree, remove it before the tree is dropped";

variant_tests! {
    correct_use_does_not_panic,
    foreign_context_is_caught,
    double_add_is_caught,
    priority_out_of_range_is_caught,
    drop_of_a_tree_with_joblets_is_caught,
}

/// Runs `test` and returns the message of its panic, or `None` if it does not panic.
fn panic_message(test: impl FnOnce()) -> Option<String> {
    let payload = catch_unwind(AssertUnwindSafe(test)).err()?;

    Some(match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => (*payload.downcast::<&str>().unwrap()).to_owned(),
    })
}

fn assert_panics(expected_message: &str, test: impl FnOnce()) {
    assert_eq!(panic_message(test).as_deref(), Some(expected_message));
}

#[test]
fn assert_checks_follow_the_build() {
    // Cargo builds this test with the features and the profile of the library.
    assert_eq!(
        HAS_ASSERT_CHECKS,
        cfg!(debug_assertions) || cfg!(feature = "assert_checks")
    );
}

#[test]
fn starved_removals_do_not_grow_the_context() {
    joblet::tree_settings! {
        struct StarvedRemovals {
            const STARVED_REMOVAL_PERIOD: u32 = 8;
        }
    }

    // A context always holds the state of the starved removals, so turning them on adds no size.
    assert_eq!(
        size_of::<ThreadContext<'_, NUM_PRIORITIES, StarvedRemovals>>(),
        size_of::<ThreadContext<'_, NUM_PRIORITIES>>()
    );
}

#[test]
fn tag_out_of_range_is_caught_in_every_build() {
    let joblets = Joblets::new(1);

    assert_eq!(JobletPtr::new(joblets.get(0), MAX_TAG).tag(), MAX_TAG);
    assert_panics("a tag holds three bits", || {
        JobletPtr::new(joblets.get(0), MAX_TAG + 1);
    });
}

#[test]
fn unaligned_joblet_is_caught_in_every_build() {
    let unaligned_joblet = NonNull::<Joblet>::dangling().map_addr(|address| address | 1);

    assert_panics("a joblet must be aligned", || {
        JobletPtr::new(unaligned_joblet, 0);
    });
}

fn correct_use_does_not_panic<S: TestSettings>() {
    let joblets = Joblets::new(1);
    let joblet = joblets.get(0);

    let message = panic_message(|| {
        let tree = TestTree::<S>::new(1).unwrap();
        let mut context = TestContext::new(&tree);

        // Twice: a joblet can be added again once it came back.
        for _ in 0..2 {
            add(&tree, &mut context, joblet, Priority::Realtime.into());
            assert_eq!(tree.try_remove(&mut context), Some(joblet));
        }
    });

    assert_eq!(message, None);
}

fn foreign_context_is_caught<S: TestSettings>() {
    if !catches_foreign_contexts::<S>() {
        return;
    }

    let joblets = Joblets::new(1);
    let joblet = joblets.get(0);
    let tree = TestTree::<S>::new(1).unwrap();
    let other_tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&other_tree);

    assert_panics(FOREIGN_CONTEXT, || add(&tree, &mut context, joblet, 0));
    assert_panics(FOREIGN_CONTEXT, || {
        add_batch(&tree, &mut context, &[joblet], 0);
    });
    assert_panics(FOREIGN_CONTEXT, || {
        tree.try_remove(&mut context);
    });
    assert_panics(FOREIGN_CONTEXT, || {
        tree.try_remove_masked(&mut context, 1, 0);
    });
    assert_panics(FOREIGN_CONTEXT, || {
        tree.try_remove_final(&mut context, 1, 0);
    });
}

fn double_add_is_caught<S: TestSettings>() {
    // It breaks the contract of `Tree::add`, so there is nothing to test without the checks.
    if !HAS_ASSERT_CHECKS {
        return;
    }

    let joblets = Joblets::new(2);
    let [joblet, joblet_added_twice] = [0, 1].map(|index| joblets.get(index));
    let priority = Priority::Normal.into();

    let tree = TestTree::<S>::new(1).unwrap();
    let other_tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);
    let mut other_context = TestContext::new(&other_tree);

    add(&tree, &mut context, joblet, priority);

    assert_panics(ALREADY_ADDED, || {
        add(&tree, &mut context, joblet, priority);
    });
    assert_panics(ALREADY_ADDED, || {
        add(&other_tree, &mut other_context, joblet, priority);
    });
    assert_panics(ALREADY_ADDED, || {
        add_batch(&tree, &mut context, &[joblet], priority);
    });
    assert_panics(ALREADY_ADDED, || {
        add_batch(&tree, &mut context, &[joblet_added_twice; 2], priority);
    });

    // The refused adds left the trees alone.
    assert_eq!(tree.try_remove(&mut context), Some(joblet));
    assert_eq!(tree.try_remove(&mut context), None);
    assert_eq!(other_tree.try_remove(&mut other_context), None);
}

fn priority_out_of_range_is_caught<S: TestSettings>() {
    // It breaks the contract of `Tree::add`, so there is nothing to test without the checks.
    if !HAS_ASSERT_CHECKS {
        return;
    }

    let joblets = Joblets::new(1);
    let joblet = joblets.get(0);
    let tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    for priority in [NUM_PRIORITIES as u32, u32::MAX] {
        assert_panics(PRIORITY_OUT_OF_RANGE, || {
            add(&tree, &mut context, joblet, priority);
        });
        assert_panics(PRIORITY_OUT_OF_RANGE, || {
            add_batch(&tree, &mut context, &[joblet], priority);
        });
    }

    // The refused adds did not touch the joblet.
    add(&tree, &mut context, joblet, Priority::Low.into());
    assert_eq!(tree.try_remove(&mut context), Some(joblet));
}

fn drop_of_a_tree_with_joblets_is_caught<S: TestSettings>() {
    let num_resident = TestTree::<S>::NUM_JOBLETS_PER_SUBTREE;

    // One resident joblet, and then a full tree with one on a spill list.
    for num_joblets in [1, num_resident + 1] {
        let joblets = Joblets::new(num_joblets);

        let message = panic_message(|| {
            let tree = TestTree::<S>::new(1).unwrap();
            let mut context = TestContext::new(&tree);

            add_range(
                &tree,
                &mut context,
                &joblets,
                0..num_joblets,
                Priority::Normal,
            );
        });

        assert_eq!(message.as_deref(), HAS_ASSERT_CHECKS.then_some(NOT_EMPTY));
    }
}
