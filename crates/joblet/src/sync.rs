// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The atomics and cells of the tree, replaced by the ones of loom when it model checks the crate (`--cfg loom`).

#[cfg(not(loom))]
pub use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, fence};
#[cfg(loom)]
pub use loom::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, fence};

pub use core::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};

/// A plain value that the protocol of the tree hands from thread to thread.
#[repr(transparent)]
pub struct Slot<T> {
    #[cfg(not(loom))]
    value: core::cell::UnsafeCell<T>,
    #[cfg(loom)]
    value: loom::cell::UnsafeCell<T>,
}

impl<T: Copy> Slot<T> {
    #[cfg(not(loom))]
    #[inline]
    pub(crate) const fn new(value: T) -> Self {
        Self {
            value: core::cell::UnsafeCell::new(value),
        }
    }

    #[cfg(loom)]
    pub(crate) fn new(value: T) -> Self {
        Self {
            value: loom::cell::UnsafeCell::new(value),
        }
    }

    /// Reads the value.
    ///
    /// # Safety
    /// No other thread may write to the slot at the same time.
    #[inline(always)]
    pub(crate) unsafe fn get(&self) -> T {
        #[cfg(not(loom))]
        // SAFETY: the caller rules out a concurrent write.
        unsafe {
            *self.value.get()
        }
        #[cfg(loom)]
        // SAFETY: the caller rules out a concurrent write, and loom checks it.
        self.value.with(|value| unsafe { *value })
    }

    /// Writes the value.
    ///
    /// # Safety
    /// No other thread may read or write the slot at the same time.
    #[inline(always)]
    pub(crate) unsafe fn set(&self, new_value: T) {
        #[cfg(not(loom))]
        // SAFETY: the caller rules out a concurrent access.
        unsafe {
            *self.value.get() = new_value;
        }
        #[cfg(loom)]
        // SAFETY: the caller rules out a concurrent access, and loom checks it.
        self.value.with_mut(|value| unsafe { *value = new_value });
    }
}

/// Orders a locked publish before the loads that follow it.
///
/// A locked read-modify-write is already a full barrier on x86-64, so only the compiler has to be held back there.
#[inline(always)]
pub fn full_barrier_after_rmw() {
    #[cfg(all(target_arch = "x86_64", not(any(loom, miri))))]
    core::sync::atomic::compiler_fence(SeqCst);
    #[cfg(not(all(target_arch = "x86_64", not(any(loom, miri)))))]
    fence(SeqCst);
}

/// Serializes the core briefly after a contended clear or restore of a root mask.
///
/// `lfence` drains dispatch on x86-64 (`pause`, about 5 cycles on Zen+, does not and recovers almost none of the gain),
/// and `isb` flushes the pipeline on `AArch64` (`yield` is a no-op on Apple silicon). This is an optimization only:
/// other targets do nothing, and neither do loom and Miri.
#[inline(always)]
#[cfg_attr(
    any(loom, miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))),
    expect(clippy::missing_const_for_fn, reason = "empty on this target only")
)]
pub fn root_clear_pause() {
    #[cfg(all(target_arch = "x86_64", not(any(loom, miri))))]
    // SAFETY: SSE2 is part of x86-64.
    unsafe {
        core::arch::x86_64::_mm_lfence();
    }
    #[cfg(all(target_arch = "aarch64", not(any(loom, miri))))]
    // SAFETY: `isb` has no effect on registers or memory.
    unsafe {
        core::arch::asm!("isb", options(nostack, preserves_flags));
    }
}

/// Tells the compiler that `condition` is usually true.
#[inline(always)]
pub const fn likely(condition: bool) -> bool {
    if !condition {
        core::hint::cold_path();
    }
    condition
}

/// Tells the compiler that `condition` is usually false.
#[inline(always)]
pub const fn unlikely(condition: bool) -> bool {
    if condition {
        core::hint::cold_path();
    }
    condition
}
