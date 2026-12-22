// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

/// Optional names for the priorities of a tree of four.
///
/// A tree takes any priority count up to [`MAX_PRIORITIES`](crate::MAX_PRIORITIES) and a `u32` on every call, so
/// this type is not part of its interface. Convert it with `u32::from(Priority::High)`, or define your own for a tree
/// with another number of priorities.
///
/// Lower values are more important: workers drain [`Realtime`](Self::Realtime) (0) before [`High`](Self::High) (1),
/// [`Normal`](Self::Normal) (2) and [`Low`](Self::Low) (3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Priority {
    /// The highest priority: starved removals never skip it, and boosts never raise into it.
    Realtime = 0,
    /// High priority.
    High = 1,
    /// Normal priority.
    Normal = 2,
    /// The lowest priority.
    Low = 3,
}

impl From<Priority> for u32 {
    #[inline]
    fn from(priority: Priority) -> Self {
        priority as Self
    }
}
