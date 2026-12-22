// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

use core::fmt;
use core::ptr::NonNull;

use joblet::Joblet;

use crate::table::{Erased, Table, table_of};
use crate::{BoostContext, Build, ThreadContext, TreeStats};

/// The subtrees of a [`Tree`]. Give every worker thread a subtree of its own.
///
/// Several domains add a mask level. Use them for more than 64 threads, or to group the subtrees by the cores that
/// share a cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout<'sizes> {
    /// This many subtrees under one mask, up to 64: see [`joblet::SingleDomain`].
    SingleDomain(u32),
    /// This many subtrees in domains of 64 with the rest in the last one, up to 4096: see [`joblet::MultiDomain`].
    MultiDomain(u32),
    /// One domain per element, with that many subtrees: one per group of cores that share a cache, for example.
    ///
    /// Up to 64 domains of 1 to 64 subtrees. The subtrees of a domain have consecutive indices.
    Domains(&'sizes [u32]),
}

/// A [`joblet::Tree`] of [`NUM_PRIORITIES`](crate::NUM_PRIORITIES) priorities, in the build that the processor runs
/// best.
///
/// The methods are those of [`joblet::Tree`], which documents them.
pub struct Tree {
    // The pointers of the hot functions are copies, so that a call loads one line. An add or a removal pays one load
    // and one indirect call.
    add: unsafe fn(Erased, Erased, NonNull<Joblet>, u32),
    try_remove: unsafe fn(Erased, Erased) -> Option<NonNull<Joblet>>,
    try_remove_masked: unsafe fn(Erased, Erased, u32, u64) -> Option<NonNull<Joblet>>,
    add_batch: unsafe fn(Erased, Erased, &[NonNull<Joblet>], u32),
    pub(crate) pointer: Erased,
    pub(crate) table: &'static Table,
    build: Build,
}

// SAFETY: the pointer owns a `joblet::Tree`, which is both.
unsafe impl Send for Tree {}
// SAFETY: as above.
unsafe impl Sync for Tree {}

impl Tree {
    /// Creates a tree in the fastest build that this processor runs.
    ///
    /// Returns `None` when the layout has no subtree or too many, and when the allocation fails.
    pub fn new(layout: Layout<'_>) -> Option<Self> {
        Self::with_build(Build::selected(), layout)
    }

    /// Creates a tree in a build of your choice. Returns `None` as well when this processor does not run it.
    pub fn with_build(build: Build, layout: Layout<'_>) -> Option<Self> {
        if !build.is_supported() {
            return None;
        }

        let table = table_of(build, layout);
        // SAFETY: the processor runs the build.
        let pointer = unsafe { (table.new_tree)(layout) }?;

        Some(Self {
            add: table.add,
            try_remove: table.try_remove,
            try_remove_masked: table.try_remove_masked,
            add_batch: table.add_batch,
            pointer,
            table,
            build,
        })
    }

    /// Returns the build of this tree.
    pub const fn build(&self) -> Build {
        self.build
    }

    /// Returns true if the tree has work at a priority of `priority_mask`. See [`joblet::Tree::contains`].
    pub fn contains(&self, priority_mask: u32) -> bool {
        // SAFETY: the tree is of this table.
        unsafe { (self.table.contains)(self.pointer, priority_mask) }
    }

    /// Returns true if the tree has no work. See [`joblet::Tree::is_empty`].
    ///
    /// Read-only and best effort: it may return true while another thread moves a joblet inside the tree.
    pub fn is_empty(&self) -> bool {
        // SAFETY: the tree is of this table.
        unsafe { (self.table.is_empty)(self.pointer) }
    }

    /// Returns true if the tree has more important work than `priority`. See [`joblet::Tree::contains_below`].
    pub fn contains_below(&self, priority: u32) -> bool {
        // SAFETY: the tree is of this table.
        unsafe { (self.table.contains_below)(self.pointer, priority) }
    }

    /// Counts the joblets and the free entries. Flush the contexts first, so that the counts balance. See
    /// [`joblet::Tree::stats`].
    pub fn stats(&self) -> TreeStats {
        // SAFETY: the tree is of this table.
        unsafe { (self.table.stats)(self.pointer) }
    }

    /// Adds a joblet at a priority. See [`joblet::Tree::add`].
    ///
    /// # Panics
    /// If the context is of another tree.
    ///
    /// # Safety
    /// * `priority` must be less than [`NUM_PRIORITIES`](crate::NUM_PRIORITIES).
    /// * The joblet must stay alive and at its address until a removal returns it, and be in no tree already.
    /// * Any thread that uses this tree may get the joblet, so whatever its user does with it there must be sound.
    #[inline]
    pub unsafe fn add(
        &self,
        context: &mut ThreadContext<'_>,
        joblet: NonNull<Joblet>,
        priority: u32,
    ) {
        let context = context.checked(self);
        // SAFETY: the tree and the context are of this table, and the caller vouches for the joblet.
        unsafe { (self.add)(self.pointer, context, joblet, priority) };
    }

    /// Adds a run of joblets at one priority. See [`joblet::Tree::add_batch`].
    ///
    /// # Panics
    /// If the context is of another tree.
    ///
    /// # Safety
    /// As for [`Self::add`], for every joblet. A joblet must not be twice in the run.
    #[inline]
    pub unsafe fn add_batch(
        &self,
        context: &mut ThreadContext<'_>,
        joblets: &[NonNull<Joblet>],
        priority: u32,
    ) {
        let context = context.checked(self);
        // SAFETY: the tree and the context are of this table, and the caller vouches for the joblets.
        unsafe { (self.add_batch)(self.pointer, context, joblets, priority) };
    }

    /// Removes one of the most important joblets, or returns `None` if it finds none. See [`joblet::Tree::try_remove`].
    ///
    /// # Panics
    /// If the context is of another tree.
    #[inline]
    pub fn try_remove(&self, context: &mut ThreadContext<'_>) -> Option<NonNull<Joblet>> {
        let context = context.checked(self);
        // SAFETY: the tree and the context are of this table.
        unsafe { (self.try_remove)(self.pointer, context) }
    }

    /// Removes a joblet of the priorities and the subtrees of two masks. See [`joblet::Tree::try_remove_masked`].
    ///
    /// # Panics
    /// If the context is of another tree.
    #[inline]
    pub fn try_remove_masked(
        &self,
        context: &mut ThreadContext<'_>,
        priority_mask: u32,
        steal_mask: u64,
    ) -> Option<NonNull<Joblet>> {
        let context = context.checked(self);
        // SAFETY: the tree and the context are of this table.
        unsafe { (self.try_remove_masked)(self.pointer, context, priority_mask, steal_mask) }
    }

    /// The last removal of a worker before it sleeps. See [`joblet::Tree::try_remove_final`].
    ///
    /// # Panics
    /// If the context is of another tree.
    pub fn try_remove_final(
        &self,
        context: &mut ThreadContext<'_>,
        priority_mask: u32,
        steal_mask: u64,
    ) -> Option<NonNull<Joblet>> {
        let context = context.checked(self);
        // SAFETY: the tree and the context are of this table.
        unsafe { (self.table.try_remove_final)(self.pointer, context, priority_mask, steal_mask) }
    }

    /// Raises up to `num_joblets` joblets of every priority by one, and returns how many it raised. See
    /// [`joblet::Tree::boost_n`].
    ///
    /// # Panics
    /// If the context is of another tree.
    pub fn boost_n(&self, context: &mut BoostContext<'_>, num_joblets: u32) -> u32 {
        let context = context.checked(self);
        // SAFETY: the tree and the context are of this table.
        unsafe { (self.table.boost_n)(self.pointer, context, num_joblets) }
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        // SAFETY: the tree is of this table, and the contexts that borrow it are gone.
        unsafe { (self.table.drop_tree)(self.pointer) };
    }
}

impl fmt::Debug for Tree {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Tree")
            .field("build", &self.build)
            .finish_non_exhaustive()
    }
}
