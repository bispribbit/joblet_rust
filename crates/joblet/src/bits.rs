// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Bit scans, and the lanes of the descent bias.
//!
//! The tree and the contexts both write the bias, so its layout is defined once, here.

/// Returns a mask with every bit at or above `lane` set.
///
/// Callers compute this mask once per descent so that they do not repeat the shift at each level.
#[inline(always)]
pub fn lane_and_above_mask(lane: u32) -> u64 {
    joblet_assert!(lane < 64, "lane out of range");

    u64::MAX << (lane & 63)
}

/// Returns the lowest set bit of `mask` at or above the lane, or wraps to its lowest set bit.
///
/// The caller computes `at_or_above_lane_mask` beforehand, see [`lane_and_above_mask`], which saves a shift per scan.
///
/// Returns an isolated bit rather than an index because the reservation and the clear of the parent masks need the bit
/// first. Callers compute the index after the reservation, which keeps it off the dependency chain of the atomic.
///
/// Do not replace this with a rotate: it is about 0.3ns slower in C++, because it keeps both the lane and its negation
/// live at each level.
#[inline(always)]
pub fn scan_bit_from(mask: u64, at_or_above_lane_mask: u64) -> u64 {
    // Callers check for an empty mask before they call this.
    joblet_assert!(mask != 0, "mask must not be zero");

    let at_or_above = mask & at_or_above_lane_mask;
    // Wrap to the lowest set bit when no bit is set at or above the lane.
    let candidate = if at_or_above != 0 { at_or_above } else { mask };

    candidate.isolate_lowest_one()
}

/// Returns up to `num_wanted` set bits of `mask`, from the lane upward and then from bit 0.
///
/// Batch adds reserve several free entries with this mask in one read-modify-write, and bulk steals several joblets.
/// The lane of each thread spreads concurrent adds across different bits of the same leaf.
///
/// No single instruction extracts the lowest set bits, so this loop builds the mask in registers before the atomic.
#[inline]
pub fn scan_bits_from(mask: u64, at_or_above_lane_mask: u64, mut num_wanted: u32) -> u64 {
    // Callers check for an empty mask before they call this.
    joblet_assert!(mask != 0, "mask must not be zero");

    // The bits at or above the lane first, then the ones below it, in the order of `scan_bit_from`.
    let mut candidates = mask & at_or_above_lane_mask;
    let mut wrapped = mask & !at_or_above_lane_mask;
    let mut selected = 0;

    while num_wanted != 0 {
        if candidates == 0 {
            // Wrap to the bits below the lane, once: the loop stops when both are empty.
            candidates = wrapped;
            wrapped = 0;

            if candidates == 0 {
                // The mask has fewer than `num_wanted` bits.
                break;
            }
        }

        let bit = candidates.isolate_lowest_one();

        selected |= bit;
        candidates ^= bit;
        num_wanted -= 1;
    }

    selected
}

/// Returns true if `mask` has at least `NUM_BITS` set bits, with a short chain of lowest-bit clears.
///
/// This does not count the bits because baseline x86-64 lacks POPCNT. `NUM_BITS` is a constant, so the loop unrolls.
#[inline(always)]
pub fn has_at_least_bits<const NUM_BITS: u32>(mut mask: u64) -> bool {
    const { assert!(NUM_BITS != 0, "NUM_BITS must not be zero") };

    for _ in 1..NUM_BITS {
        mask &= mask.wrapping_sub(1);
    }

    mask != 0
}

/// Returns a mask with the bits `low..high` set, where `low <= high <= 64`.
#[inline(always)]
pub fn bit_range_mask(low: u32, high: u32) -> u64 {
    joblet_assert!(low <= high && high <= 64, "bit range out of bounds");

    low_bits_mask(high) & !low_bits_mask(low)
}

/// Returns a mask with the lowest `num_bits` bits set, all 64 of them from 64 up.
#[inline(always)]
pub const fn low_bits_mask(num_bits: u32) -> u64 {
    if num_bits >= 64 {
        u64::MAX
    } else {
        (1 << num_bits) - 1
    }
}

/// The lanes of a descent bias: a flat entry index split into its joblet, its leaf and its subtree.
///
/// Adding 1 to a bias advances it and carries from lane to lane.
///
/// The joblet lane is in the lowest bits, the leaf lane above it, and the subtree lane starts where the entries of a
/// subtree end.
pub struct BiasLayout {
    joblet_mask: u32,
    leaf_shift: u32,
    leaf_mask: u32,
    subtree_shift: u32,
    subtree_mask: u32,
}

impl BiasLayout {
    /// Every level must be a power of 2, so that the lanes align with a flat entry index. A leaf and a subtree must
    /// also fit in one mask of 64 bits. In a tree of several domains, the subtree lane covers the two masks above.
    pub(crate) const fn new(
        num_leaf_nodes_per_subtree: u32,
        num_joblets_per_leaf_node: u32,
        max_subtrees: u32,
    ) -> Self {
        assert!(
            num_leaf_nodes_per_subtree.is_power_of_two() && num_leaf_nodes_per_subtree <= 64,
            "NUM_LEAF_NODES_PER_SUBTREE must be a power of 2 from 1 to 64"
        );
        assert!(
            num_joblets_per_leaf_node.is_power_of_two() && num_joblets_per_leaf_node <= 64,
            "NUM_JOBLETS_PER_LEAF_NODE must be a power of 2 from 1 to 64"
        );
        assert!(
            max_subtrees.is_power_of_two() && max_subtrees <= 4096,
            "the subtree count must be a power of 2 from 1 to 4096"
        );

        let leaf_shift = num_joblets_per_leaf_node.trailing_zeros();

        Self {
            joblet_mask: num_joblets_per_leaf_node - 1,
            leaf_shift,
            leaf_mask: num_leaf_nodes_per_subtree - 1,
            subtree_shift: leaf_shift + num_leaf_nodes_per_subtree.trailing_zeros(),
            subtree_mask: max_subtrees - 1,
        }
    }

    #[inline(always)]
    pub(crate) const fn joblet_lane(&self, bias: u32) -> u32 {
        bias & self.joblet_mask
    }

    #[inline(always)]
    pub(crate) const fn leaf_lane(&self, bias: u32) -> u32 {
        (bias >> self.leaf_shift) & self.leaf_mask
    }

    #[inline(always)]
    pub(crate) const fn subtree_lane(&self, bias: u32) -> u32 {
        (bias >> self.subtree_shift) & self.subtree_mask
    }

    /// Returns the first bias of a context: its own subtree, and lanes that set the contexts of one subtree apart.
    pub(crate) const fn make_bias(&self, subtree_index: u32, alias_index: u32) -> u32 {
        (subtree_index << self.subtree_shift)
            | ((alias_index & self.leaf_mask) << self.leaf_shift)
            | (alias_index & self.joblet_mask)
    }
}
