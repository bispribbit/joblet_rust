// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

use core::fmt;

use crate::Tree;
use crate::table::Erased;

#[cold]
#[inline(never)]
#[expect(
    clippy::panic,
    reason = "a context of another tree is a bug of the caller, and would corrupt both trees"
)]
fn invalid_context_trap() -> ! {
    panic!("the context is bound to another tree")
}

/// The state of a worker thread: see [`joblet::ThreadContext`]. Every worker needs its own.
///
/// It owns a context whose type matches the build and the topology of its tree. Dropping it returns the free entries
/// that it holds.
pub struct ThreadContext<'tree> {
    /// Made by the table of `tree`.
    context: Erased,
    tree: &'tree Tree,
}

// SAFETY: the pointer owns a `joblet::ThreadContext`, which is `Send`.
unsafe impl Send for ThreadContext<'_> {}

impl<'tree> ThreadContext<'tree> {
    /// Binds a context to the next subtree of the tree, round robin.
    pub fn new(tree: &'tree Tree) -> Self {
        Self::bind(tree, None)
    }

    /// Binds a context to the subtree `subtree_index`, modulo the number of subtrees.
    pub fn with_subtree(tree: &'tree Tree, subtree_index: u32) -> Self {
        Self::bind(tree, Some(subtree_index))
    }

    fn bind(tree: &'tree Tree, subtree_index: Option<u32>) -> Self {
        // SAFETY: the tree is of this table, and outlives the context.
        let context = unsafe { (tree.table.new_thread_context)(tree.pointer, subtree_index) };

        Self { context, tree }
    }

    /// Returns the tree of this context.
    pub const fn tree(&self) -> &'tree Tree {
        self.tree
    }

    /// Returns the index of the home subtree of this context.
    pub fn subtree_index(&self) -> u32 {
        // SAFETY: the context is of this table.
        unsafe { (self.tree.table.subtree_index)(self.context) }
    }

    /// Returns the free entries that this context holds to the tree. Call it before the thread parks, and before
    /// [`Tree::stats`].
    pub fn flush(&mut self) {
        // SAFETY: the context is of this table, and nothing else uses it.
        unsafe { (self.tree.table.flush)(self.context) };
    }

    /// Returns the pointer to hand to the functions of `tree`.
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "one compare on the path of every call"
    )]
    #[expect(
        clippy::needless_pass_by_ref_mut,
        reason = "the functions of the table change the context behind the pointer"
    )]
    pub(crate) fn checked(&mut self, tree: &Tree) -> Erased {
        if !core::ptr::eq(self.tree, tree) {
            invalid_context_trap();
        }
        self.context
    }
}

impl Drop for ThreadContext<'_> {
    fn drop(&mut self) {
        // SAFETY: the context is of this table, and nothing uses it after this.
        unsafe { (self.tree.table.drop_thread_context)(self.context) };
    }
}

impl fmt::Debug for ThreadContext<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ThreadContext")
            .field("subtree_index", &self.subtree_index())
            .finish_non_exhaustive()
    }
}

/// The state of a heartbeat thread that raises waiting joblets: see [`joblet::BoostContext`].
///
/// It owns a context whose type matches the build and the topology of its tree. Every heartbeat thread needs its own.
pub struct BoostContext<'tree> {
    /// Made by the table of `tree`.
    context: Erased,
    tree: &'tree Tree,
}

// SAFETY: the pointer owns a `joblet::BoostContext`, which is `Send`.
unsafe impl Send for BoostContext<'_> {}

impl<'tree> BoostContext<'tree> {
    /// Binds a context to a tree.
    pub fn new(tree: &'tree Tree) -> Self {
        // SAFETY: the tree is of this table, and outlives the context.
        let context = unsafe { (tree.table.new_boost_context)(tree.pointer) };

        Self { context, tree }
    }

    #[expect(
        clippy::needless_pass_by_ref_mut,
        reason = "the functions of the table change the context behind the pointer"
    )]
    pub(crate) fn checked(&mut self, tree: &Tree) -> Erased {
        if !core::ptr::eq(self.tree, tree) {
            invalid_context_trap();
        }
        self.context
    }
}

impl Drop for BoostContext<'_> {
    fn drop(&mut self) {
        // SAFETY: the context is of this table, and nothing uses it after this.
        unsafe { (self.tree.table.drop_boost_context)(self.context) };
    }
}

impl fmt::Debug for BoostContext<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BoostContext")
            .finish_non_exhaustive()
    }
}
