// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/test_joblet_boost_context.cpp`.
//!
//! Not ported, because the type system rules the scenario out:
//!  * "boost context refuses a tree with no subtrees": there is no such tree, and a context is always bound.
//!  * "assert checks catch boost context generation mismatch at reused tree address": a context borrows its tree, so it
//!    cannot outlive it.
//!  * The unbound context and the second `initialize` of the remaining test. A boost with the context of another tree
//!
//! What a boost does to the contents of a tree is tested in `boost.rs`.
//!    returns 0 in C++, and panics here.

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
    Joblets, NUM_PRIORITIES, TestContext, TestSettings, TestTree, add, drain_and_count, panics,
    variant_tests,
};
use joblet::{BoostContext, Priority};

variant_tests! {
    refuses_a_boost_context_of_another_tree,
}

fn refuses_a_boost_context_of_another_tree<S: TestSettings>() {
    let joblets = Joblets::new(3);
    let tree = TestTree::<S>::new(1).unwrap();
    let other_tree = TestTree::<S>::new(1).unwrap();
    let mut context = TestContext::new(&tree);

    // One normal joblet above two low ones: a boost raises both.
    for (index, priority) in (0..).zip([Priority::Normal, Priority::Low, Priority::Low]) {
        add(&tree, &mut context, joblets.get(index), priority.into());
    }

    let mut boost_context = BoostContext::<NUM_PRIORITIES, S>::new(&tree);
    let mut other_boost_context = BoostContext::<NUM_PRIORITIES, S>::new(&other_tree);

    // A boost context of another tree must fail the check of the tree, and leave the joblets alone.
    assert!(panics(|| {
        tree.boost_n(&mut other_boost_context, 8);
    }));
    assert_eq!(tree.stats().num_joblets, [0, 0, 1, 2]);

    assert!(panics(|| {
        other_tree.boost_n(&mut boost_context, 8);
    }));
    assert_eq!(tree.boost_n(&mut boost_context, 8), 2);
    assert_eq!(tree.stats().num_joblets, [0, 0, 3, 0]);

    let num_removed = drain_and_count(&tree, &mut context);
    assert_eq!(num_removed, 3);
}
