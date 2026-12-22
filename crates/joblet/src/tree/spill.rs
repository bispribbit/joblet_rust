// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Spill lists: the joblets that found no free entry.
//!
//! Producers push onto a lock-free stack per subtree and priority. Whoever holds the claim of the subtree moves the
//! stacks onto first-in first-out drain lists, and pops from those. A count per subtree and priority goes up before a
//! joblet becomes visible.
//!
//! The spilled masks above the counts are hints that only a thread with the claim clears. Unlike the work masks, writes
//! to them may be guarded by a load, because a clear re-checks the count with a read-modify-write.
//!
//! See `spill_list.md` in `docs/details` of the C++ library.

use core::ptr;

use super::{INVALID_INDEX, Tree, work_masks::AddResult};
use crate::bits::{lane_and_above_mask, scan_bit_from};
use crate::joblet::{Handle, Joblet, SpillLink};
use crate::node::Subtree;
use crate::settings::TreeSettings;
use crate::sync::{AcqRel, Acquire, AtomicU64, Relaxed, Release, likely, unlikely};
use crate::thread_context::ThreadContext;

const UNCLAIMED: u32 = 0;
const CLAIMED: u32 = 1;

impl<const N: usize, S: TreeSettings> Tree<N, S> {
    /// Selects the mask of any priority in the methods that take a `spill_priority`.
    const ANY_SPILL_PRIORITY: u32 = N as u32;

    /// Returns true if any subtree may hold spilled joblets.
    ///
    /// A hint: a stale answer costs an empty scan, or leaves the joblets to the next retry, which fits a best-effort
    /// removal. The load is relaxed, because the claim and the exchange of the stack synchronize the drain itself.
    ///
    /// A tree of one subtree has no spilled masks, so it reads the counts of its subtree instead.
    #[inline(always)]
    pub(super) fn has_spilled_work(&self) -> bool {
        if Self::IS_SINGLE_SUBTREE {
            let subtree = self.subtree(0);
            let mut num_spilled = 0;

            unroll_priorities!(N, 0, |PRIORITY| {
                num_spilled |= subtree.num_spilled(PRIORITY).load(Relaxed);
            });

            num_spilled != 0
        } else {
            self.root().spilled().load(Relaxed) != 0
        }
    }

    /// Takes the claim of the spill lists of a subtree. It tries once: a thread that loses the claim moves on and never
    /// blocks.
    #[inline(always)]
    fn try_claim_spill_lists(subtree: &Subtree<N>) -> bool {
        subtree
            .spill
            .claim
            .compare_exchange(UNCLAIMED, CLAIMED, Acquire, Relaxed)
            .is_ok()
    }

    /// Releases the claim, and publishes the writes to the drain lists to its next holder.
    #[inline(always)]
    fn release_spill_lists(subtree: &Subtree<N>) {
        subtree.spill.claim.store(UNCLAIMED, Release);
    }

    /// Counts joblets before they become visible, and sets the spilled masks when they are the first ones.
    #[inline]
    fn increase_spilled_count(
        &self,
        subtree: &Subtree<N>,
        subtree_index: u32,
        priority: u32,
        num_joblets: u32,
    ) {
        // Acquire pairs with the re-check of a clear when this increment comes after it, which makes the loads that
        // guard the writes below sound.
        let old_count = subtree
            .num_spilled(priority)
            .fetch_add(num_joblets, Acquire);

        if Self::IS_SINGLE_SUBTREE || likely(old_count != 0) {
            return;
        }

        if Self::IS_MULTI_DOMAIN {
            self.set_spilled_domain_bit(priority, subtree_index);
            self.set_spilled_domain_bit(Self::ANY_SPILL_PRIORITY, subtree_index);
            return;
        }

        let subtree_bit = 1 << subtree_index;

        for mask in [self.root().spilled_at(priority), self.root().spilled()] {
            if mask.load(Acquire) & subtree_bit == 0 {
                mask.fetch_or(subtree_bit, Release);
            }
        }
    }

    /// Uncounts joblets under the claim. The masks are cleared later, when a pop finds the lists empty.
    #[inline(always)]
    fn decrease_spilled_count(subtree: &Subtree<N>, priority: u32, num_joblets: u32) {
        let old_count = subtree
            .num_spilled(priority)
            .fetch_sub(num_joblets, Relaxed);

        joblet_assert!(
            old_count >= num_joblets,
            "the spill count of a subtree went below zero"
        );
    }

    /// Returns the spilled mask of the root for one priority, or for any.
    #[inline(always)]
    fn top_spilled_mask(&self, spill_priority: u32) -> &AtomicU64 {
        if spill_priority == Self::ANY_SPILL_PRIORITY {
            self.root().spilled()
        } else {
            self.root().spilled_at(spill_priority)
        }
    }

    /// Returns the spilled mask of a domain for one priority, or for any.
    #[inline(always)]
    fn domain_spilled_mask(&self, domain_index: u32, spill_priority: u32) -> &AtomicU64 {
        let domain = self.domain(domain_index);

        if spill_priority == Self::ANY_SPILL_PRIORITY {
            domain.spilled()
        } else {
            domain.spilled_at(spill_priority)
        }
    }

    /// Sets the spilled bit of a subtree in its domain, and of the domain in the root when it had none.
    fn set_spilled_domain_bit(&self, spill_priority: u32, subtree_index: u32) {
        let domain_index = self.domain_of(subtree_index);
        let local_bit = 1 << self.local_of(subtree_index);
        let domain_mask = self.domain_spilled_mask(domain_index, spill_priority);

        // The read-modify-write synchronizes with the one of `clear_spilled_top_bit`.
        if domain_mask.load(Acquire) & local_bit != 0
            || domain_mask.fetch_or(local_bit, AcqRel) != 0
        {
            return;
        }

        let top_mask = self.top_spilled_mask(spill_priority);
        let domain_bit = 1 << domain_index;

        if top_mask.load(Acquire) & domain_bit == 0 {
            top_mask.fetch_or(domain_bit, Release);
        }
    }

    /// Restores both spilled bits after the re-check of a clear found joblets, and does not guard these writes with
    /// loads.
    fn restore_spilled_domain_bit(&self, spill_priority: u32, subtree_index: u32) {
        let domain_index = self.domain_of(subtree_index);

        self.domain_spilled_mask(domain_index, spill_priority)
            .fetch_or(1 << self.local_of(subtree_index), Release);
        self.top_spilled_mask(spill_priority)
            .fetch_or(1 << domain_index, Release);
    }

    #[inline]
    fn test_spilled_domain_bit(&self, spill_priority: u32, subtree_index: u32) -> bool {
        let domain_mask = self.domain_spilled_mask(self.domain_of(subtree_index), spill_priority);

        domain_mask.load(Relaxed) & (1 << self.local_of(subtree_index)) != 0
    }

    /// Clears the spilled bit of a domain in the root, and restores it if the domain has spilled joblets again.
    fn clear_spilled_top_bit(&self, spill_priority: u32, domain_index: u32) {
        let top_mask = self.top_spilled_mask(spill_priority);
        let domain_bit = 1 << domain_index;

        top_mask.fetch_and(!domain_bit, AcqRel);

        // A read-modify-write and not a load: `set_spilled_domain_bit` guards its writes with loads.
        if unlikely(
            self.domain_spilled_mask(domain_index, spill_priority)
                .fetch_or(0, AcqRel)
                != 0,
        ) {
            top_mask.fetch_or(domain_bit, Release);
        }
    }

    /// Calls `visit` for the subtrees with spilled joblets in the domains of `domain_mask`, from `start_subtree_index`
    /// up and then from the first one, until it returns a joblet. Clears the stale bits of the domains without spilled
    /// joblets on the way.
    #[inline]
    fn visit_spilled_subtrees(
        &self,
        spill_priority: u32,
        start_subtree_index: u32,
        domain_mask: u64,
        excluded_subtree_index: u32,
        mut visit: impl FnMut(u32) -> *mut Joblet,
    ) -> *mut Joblet {
        let start_domain_index = self.domain_of(start_subtree_index);
        let start_local_index = self.local_of(start_subtree_index);
        let domain_lane_mask = lane_and_above_mask(start_domain_index);

        let mut remaining_domains =
            self.top_spilled_mask(spill_priority).load(Relaxed) & domain_mask;

        while remaining_domains != 0 {
            let domain_bit = scan_bit_from(remaining_domains, domain_lane_mask);
            let domain_index = domain_bit.trailing_zeros();

            remaining_domains &= !domain_bit;

            let mut remaining_locals = self
                .domain_spilled_mask(domain_index, spill_priority)
                .load(Relaxed);

            if unlikely(remaining_locals == 0) {
                self.clear_spilled_top_bit(spill_priority, domain_index);
                continue;
            }

            let first_subtree_index = self.first_subtree_of(domain_index);
            let local_lane = if domain_index == start_domain_index {
                start_local_index
            } else {
                0
            };
            let local_lane_mask = lane_and_above_mask(local_lane);

            while remaining_locals != 0 {
                let local_bit = scan_bit_from(remaining_locals, local_lane_mask);
                let subtree_index = first_subtree_index + local_bit.trailing_zeros();

                remaining_locals &= !local_bit;

                if subtree_index == excluded_subtree_index {
                    continue;
                }

                let joblet = visit(subtree_index);
                if !joblet.is_null() {
                    return joblet;
                }
            }
        }

        ptr::null_mut()
    }

    /// Clears the spilled bit of a subtree at one priority, under the claim.
    fn clear_spilled_priority_bit(&self, subtree: &Subtree<N>, subtree_index: u32, priority: u32) {
        // The re-check is a read-modify-write, which orders it with `increase_spilled_count`.
        if Self::IS_MULTI_DOMAIN {
            let domain_index = self.domain_of(subtree_index);
            let local_bit = 1 << self.local_of(subtree_index);
            let old_domain_mask = self
                .domain_spilled_mask(domain_index, priority)
                .fetch_and(!local_bit, AcqRel);

            if unlikely(subtree.num_spilled(priority).fetch_add(0, AcqRel) != 0) {
                self.restore_spilled_domain_bit(priority, subtree_index);
            } else if old_domain_mask & !local_bit == 0 {
                self.clear_spilled_top_bit(priority, domain_index);
            }
        } else {
            let subtree_bit = 1 << subtree_index;

            self.root()
                .spilled_at(priority)
                .fetch_and(!subtree_bit, AcqRel);

            if unlikely(subtree.num_spilled(priority).fetch_add(0, AcqRel) != 0) {
                self.root()
                    .spilled_at(priority)
                    .fetch_or(subtree_bit, Release);
            }
        }
    }

    /// Clears the spilled bit of a subtree for any priority, under the claim.
    fn clear_spilled_subtree_bit(&self, subtree: &Subtree<N>, subtree_index: u32) {
        // The re-check of the counts is a read-modify-write here too.
        let has_spilled_joblets = || {
            (0..N as u32).any(|priority| subtree.num_spilled(priority).fetch_add(0, AcqRel) != 0)
        };

        if Self::IS_MULTI_DOMAIN {
            let domain_index = self.domain_of(subtree_index);
            let local_bit = 1 << self.local_of(subtree_index);
            let old_domain_mask = self
                .domain_spilled_mask(domain_index, Self::ANY_SPILL_PRIORITY)
                .fetch_and(!local_bit, AcqRel);

            if unlikely(has_spilled_joblets()) {
                self.restore_spilled_domain_bit(Self::ANY_SPILL_PRIORITY, subtree_index);
            } else if old_domain_mask & !local_bit == 0 {
                self.clear_spilled_top_bit(Self::ANY_SPILL_PRIORITY, domain_index);
            }
        } else {
            let subtree_bit = 1 << subtree_index;

            self.root().spilled().fetch_and(!subtree_bit, AcqRel);

            if unlikely(has_spilled_joblets()) {
                self.root().spilled().fetch_or(subtree_bit, Release);
            }
        }
    }

    /// Pushes a joblet onto the spill stack of a subtree, and then puts its stacks onto the drain lists if nobody holds
    /// the claim.
    #[inline]
    fn spill_joblet(&self, joblet: *mut Joblet, priority: u32, subtree_index: u32) {
        let subtree = self.subtree(subtree_index);
        let spill_head = subtree.spill.head(priority);

        // Count the joblet before it becomes visible, so that whoever sees it sees its count and its spilled bits too.
        self.increase_spilled_count(subtree, subtree_index, priority, 1);

        let address = S::Handle::joblet_of(joblet);
        let tag = S::Handle::tag_of(joblet);

        // Link the joblet to its successor before the release of the exchange makes it visible.
        let mut head = spill_head.load(Relaxed);

        loop {
            // SAFETY: the joblet is alive, and ours until the exchange makes it visible.
            unsafe { (*address).set_spill_link(SpillLink::new::<S::Handle>(head, tag)) };

            // Loom explores every spurious failure, so give it none.
            #[cfg(loom)]
            let result = spill_head.compare_exchange(head, address, Release, Relaxed);
            #[cfg(not(loom))]
            let result = spill_head.compare_exchange_weak(head, address, Release, Relaxed);

            match result {
                Ok(_) => break,
                Err(new_head) => head = new_head,
            }
        }

        // Put the stacks in order while nobody else does. This is best effort: the push above is all that has to
        // happen.
        if !Self::try_claim_spill_lists(subtree) {
            return;
        }

        for drain_priority in 0..N as u32 {
            Self::move_spilled_joblets_to_drain_list(subtree, drain_priority);
        }

        Self::release_spill_lists(subtree);
    }

    /// Appends the chain from `first` to `last` to a drain list, under the claim. `last` ends a list already.
    #[inline]
    fn append_to_drain_list(
        subtree: &Subtree<N>,
        priority: u32,
        first: *mut Joblet,
        last: *mut Joblet,
    ) {
        let drain_head = subtree.spill.drain_head(priority);
        let drain_tail = subtree.spill.drain_tail(priority);

        // SAFETY: the claim serializes the accesses to the drain lists, and the joblets on them are alive.
        unsafe {
            let old_tail = drain_tail.get();

            joblet_assert!(
                drain_head.get().is_null() == old_tail.is_null(),
                "a drain list has a head or a tail only"
            );

            if old_tail.is_null() {
                drain_head.set(first);
            } else {
                let tag = if S::Handle::IS_TAGGED {
                    (*old_tail).spill_link().tag::<S::Handle>()
                } else {
                    0
                };

                (*old_tail).set_spill_link(SpillLink::new::<S::Handle>(first, tag));
            }

            drain_tail.set(last);
        }
    }

    /// Moves a spill stack onto its drain list, oldest joblet first, under the claim.
    #[inline]
    fn move_spilled_joblets_to_drain_list(subtree: &Subtree<N>, priority: u32) {
        let spill_head = subtree.spill.head(priority);

        // Skip an empty stack. A stale null only leaves the stack to the next holder of the claim.
        if spill_head.load(Relaxed).is_null() {
            return;
        }

        // Acquire joins the release sequence of all the producers that pushed onto the stack.
        let newest = spill_head.swap(ptr::null_mut(), Acquire);

        // Only producers write to the stack while we hold the claim, and they never write null.
        joblet_assert!(
            !newest.is_null(),
            "a spill stack cannot go empty under the claim"
        );

        // Reverse the stack, which starts with the newest joblet. The accesses to the links are relaxed: the exchange
        // above orders them, and the release of the claim publishes them.
        let mut oldest_first = ptr::null_mut();
        let mut remaining = newest;

        while !remaining.is_null() {
            // SAFETY: the joblets of the stack are alive, and ours under the claim.
            let next = unsafe {
                let link = (*remaining).spill_link();
                (*remaining).set_spill_link(SpillLink::new::<S::Handle>(
                    oldest_first,
                    link.tag::<S::Handle>(),
                ));
                link.next::<S::Handle>()
            };

            oldest_first = remaining;
            remaining = next;
        }

        // The newest joblet is the tail of the batch.
        Self::append_to_drain_list(subtree, priority, oldest_first, newest);
    }

    /// Pops the oldest spilled joblet of a priority, under the claim. Clears a stale spilled bit when there is none.
    #[inline(always)]
    fn pop_claimed_spilled_joblet(
        &self,
        subtree: &Subtree<N>,
        subtree_index: u32,
        priority: u32,
    ) -> *mut Joblet {
        let drain_head = subtree.spill.drain_head(priority);

        // SAFETY: the claim serializes the accesses to the drain lists.
        let mut head = unsafe { drain_head.get() };

        // The list is empty: fetch what the producers pushed since.
        if head.is_null() {
            Self::move_spilled_joblets_to_drain_list(subtree, priority);

            // SAFETY: as above.
            head = unsafe { drain_head.get() };
        }

        if head.is_null() {
            // There are no joblets at this priority: clear the spilled bit if it is stale.
            let is_bit_set = if Self::IS_SINGLE_SUBTREE {
                false
            } else if Self::IS_MULTI_DOMAIN {
                self.test_spilled_domain_bit(priority, subtree_index)
            } else {
                self.root().spilled_at(priority).load(Relaxed) & (1 << subtree_index) != 0
            };

            if unlikely(is_bit_set) {
                self.clear_spilled_priority_bit(subtree, subtree_index, priority);
            }

            return ptr::null_mut();
        }

        // The claim also orders the relaxed load of the link.
        // SAFETY: the joblets on the drain list are alive, and ours under the claim.
        let link = unsafe { (*head).spill_link() };
        let next = link.next::<S::Handle>();

        // SAFETY: the claim serializes the accesses to the drain lists.
        unsafe {
            drain_head.set(next);

            // Clear the tail when the list runs empty, so that a later append does not write into a joblet that was
            // returned.
            if next.is_null() {
                subtree.spill.drain_tail(priority).set(ptr::null_mut());
            }
        }

        Self::decrease_spilled_count(subtree, priority, 1);
        S::Handle::with_tag(head, link.tag::<S::Handle>())
    }

    /// Pops the oldest spilled joblet of the most important priority of a subtree, with its priority.
    ///
    /// Returns null when there is none, and when another thread holds the claim.
    #[inline]
    fn try_pop_spilled_joblet(&self, subtree_index: u32) -> (*mut Joblet, u32) {
        let subtree = self.subtree(subtree_index);

        if !Self::try_claim_spill_lists(subtree) {
            return (ptr::null_mut(), 0);
        }

        let mut joblet = ptr::null_mut();
        let mut popped_priority = 0;

        for priority in 0..N as u32 {
            joblet = self.pop_claimed_spilled_joblet(subtree, subtree_index, priority);

            if !joblet.is_null() {
                popped_priority = priority;
                break;
            }
        }

        // There are no joblets at any priority: clear the spilled bit of the subtree if it is stale.
        if !Self::IS_SINGLE_SUBTREE && joblet.is_null() {
            let is_bit_set = if Self::IS_MULTI_DOMAIN {
                self.test_spilled_domain_bit(Self::ANY_SPILL_PRIORITY, subtree_index)
            } else {
                self.root().spilled().load(Relaxed) & (1 << subtree_index) != 0
            };

            if is_bit_set {
                self.clear_spilled_subtree_bit(subtree, subtree_index);
            }
        }

        Self::release_spill_lists(subtree);

        (joblet, popped_priority)
    }

    /// Pops a spilled joblet from our own subtree, or else from any other, with its priority. It releases the claim of
    /// one subtree before it tries the next.
    #[inline]
    fn try_pop_spilled_joblet_anywhere(&self, subtree_index: u32) -> (*mut Joblet, u32) {
        if Self::IS_SINGLE_SUBTREE {
            return self.try_pop_spilled_joblet(subtree_index);
        }

        if Self::IS_MULTI_DOMAIN {
            let mut popped_priority = 0;

            let joblet = self.visit_spilled_subtrees(
                Self::ANY_SPILL_PRIORITY,
                subtree_index,
                Self::ALL_SUBTREES_MASK,
                INVALID_INDEX,
                |spilled_subtree_index| {
                    let (joblet, priority) = self.try_pop_spilled_joblet(spilled_subtree_index);
                    popped_priority = priority;
                    joblet
                },
            );

            return (joblet, popped_priority);
        }

        let spilled_subtrees = self.root().spilled().load(Relaxed);
        let num_subtrees = self.nodes.num_subtrees;

        for offset in 0..num_subtrees {
            // Our own subtree is the common case: it needs no modulo.
            let other_index = if offset == 0 {
                subtree_index
            } else {
                (subtree_index + offset) % num_subtrees
            };

            if spilled_subtrees & (1 << other_index) != 0 {
                let popped = self.try_pop_spilled_joblet(other_index);

                if !popped.0.is_null() {
                    return popped;
                }
            }
        }

        (ptr::null_mut(), 0)
    }

    /// Takes a resident joblet of a subtree for an eviction, and returns its entry, or [`INVALID_INDEX`].
    ///
    /// The entry stays reserved, so that the caller can use it for another joblet. The search starts from the mask of
    /// the subtree and does not look at the root.
    #[inline]
    fn try_reserve_joblet_at_priority(&self, priority: u32, subtree_index: u32) -> u32 {
        let subtree = self.subtree(subtree_index);
        let subtree_mask = subtree.pending_work(priority);

        let mut tried_leaves = 0;
        let mut remaining_leaves = subtree_mask.load(Acquire);

        while remaining_leaves != 0 {
            let leaf_bit = remaining_leaves.isolate_lowest_one();
            let leaf_index =
                subtree_index * S::NUM_LEAF_NODES_PER_SUBTREE + leaf_bit.trailing_zeros();
            let leaf = self.leaf(leaf_index);

            let mut remaining_joblets = leaf.pending_work(priority).load(Acquire);

            while remaining_joblets != 0 {
                let joblet_bit = remaining_joblets.isolate_lowest_one();
                // Reserve one joblet, with acquire like a removal.
                let old_leaf_mask = leaf.pending_work(priority).fetch_and(!joblet_bit, Acquire);

                if likely(old_leaf_mask & joblet_bit != 0) {
                    if unlikely(old_leaf_mask == joblet_bit) {
                        self.clear_work_masks(priority, subtree_index, leaf, leaf_bit);
                    }

                    return leaf_index * S::NUM_JOBLETS_PER_LEAF_NODE + joblet_bit.trailing_zeros();
                }

                remaining_joblets = old_leaf_mask;
            }

            // The leaf is empty: clear its bit before the next one.
            self.clear_work_masks(priority, subtree_index, leaf, leaf_bit);

            tried_leaves |= leaf_bit;
            remaining_leaves = subtree_mask.load(Acquire) & !tried_leaves;
        }

        INVALID_INDEX
    }

    /// Adds to a full tree: spills the least important joblet of our subtree and takes its entry, or spills this one.
    ///
    /// Only looks at our own subtree: removals follow the priorities across the whole tree anyway, and an eviction
    /// elsewhere would fight over the leaves of another thread without bringing this joblet forward.
    #[inline(never)]
    pub(super) fn evict_or_spill_joblet(
        &self,
        joblet: *mut Joblet,
        priority: u32,
        subtree_index: u32,
    ) -> AddResult<S> {
        // From the lowest priority up, to displace the least important joblet.
        for evicted_priority in (priority + 1..N as u32).rev() {
            let entry_index = self.try_reserve_joblet_at_priority(evicted_priority, subtree_index);

            if entry_index == INVALID_INDEX {
                continue;
            }

            // Spill the displaced joblet before its entry is overwritten and published.
            self.spill_joblet(
                self.read_entry(entry_index),
                evicted_priority,
                subtree_index,
            );

            #[cfg(feature = "eviction_stats")]
            self.subtree(subtree_index)
                .spill
                .num_evictions
                .fetch_add(1, Relaxed);

            return self.publish_entry_for_add(entry_index, joblet, priority);
        }

        // Our subtree has nothing less important: spill the new joblet.
        self.spill_joblet(joblet, priority, subtree_index);
        self.finish_spilled_add()
    }

    /// Hands an entry that the caller owns to a spilled joblet, before anyone else can take it.
    ///
    /// Returns false when no spilled joblet took it, for example because another thread holds the claim. The caller
    /// then releases the entry itself.
    #[inline]
    pub(super) fn try_give_entry_to_spilled_joblet(
        &self,
        subtree_index: u32,
        entry_index: u32,
    ) -> bool {
        let (joblet, priority) = self.try_pop_spilled_joblet_anywhere(subtree_index);

        if joblet.is_null() {
            return false;
        }

        self.publish_entry(entry_index, joblet, priority);
        true
    }

    /// The end of every removal that found no work: jumps to the spill lists when they may hold some. A function of its
    /// own so that a removal has no stack frame.
    #[inline(never)]
    pub(super) fn try_remove_spilled_joblet_on_miss(
        &self,
        context: &ThreadContext<'_, N, S>,
    ) -> *mut Joblet {
        if likely(!self.has_spilled_work()) {
            return ptr::null_mut();
        }

        // Only this path reads the subtree of the context. This has to stay a jump.
        self.try_remove_spilled_joblet(Self::subtree_index_of_context(context))
    }

    /// Removes a spilled joblet for a caller that found no resident work. Out of line, so that its caller has no stack
    /// frame.
    #[inline(never)]
    fn try_remove_spilled_joblet(&self, subtree_index: u32) -> *mut Joblet {
        let (joblet, _) = self.try_pop_spilled_joblet_anywhere(subtree_index);

        Self::mark_removed(joblet);
        joblet
    }

    /// Pops the oldest spilled joblet of one priority of a subtree. The spilled bit for any priority stays as it is,
    /// because the other priorities may still have joblets.
    fn try_pop_spilled_joblet_at_priority(&self, subtree_index: u32, priority: u32) -> *mut Joblet {
        let subtree = self.subtree(subtree_index);

        if !Self::try_claim_spill_lists(subtree) {
            return ptr::null_mut();
        }

        let joblet = self.pop_claimed_spilled_joblet(subtree, subtree_index, priority);

        Self::release_spill_lists(subtree);
        joblet
    }

    /// Removes a spilled joblet of one priority from our own subtree, or else from the subtrees of `subtree_mask`,
    /// which holds one bit per domain in a tree of several domains.
    pub(super) fn try_remove_spilled_joblet_at_priority(
        &self,
        subtree_index: u32,
        priority: u32,
        subtree_mask: u64,
    ) -> *mut Joblet {
        let mut joblet = ptr::null_mut();

        if Self::IS_SINGLE_SUBTREE {
            if self.subtree(0).num_spilled(priority).load(Relaxed) != 0 {
                joblet = self.try_pop_spilled_joblet_at_priority(0, priority);
            }
        } else if Self::IS_MULTI_DOMAIN {
            // Our own subtree counts whatever the mask is. The others need the bit of their domain.
            if self.test_spilled_domain_bit(priority, subtree_index) {
                joblet = self.try_pop_spilled_joblet_at_priority(subtree_index, priority);
            }

            if joblet.is_null() {
                joblet = self.visit_spilled_subtrees(
                    priority,
                    subtree_index,
                    subtree_mask,
                    subtree_index,
                    |spilled_subtree_index| {
                        self.try_pop_spilled_joblet_at_priority(spilled_subtree_index, priority)
                    },
                );
            }
        } else {
            let spilled_subtrees = self.root().spilled_at(priority).load(Relaxed) & subtree_mask;
            let num_subtrees = self.nodes.num_subtrees;

            for offset in 0..num_subtrees {
                let other_index = (subtree_index + offset) % num_subtrees;

                if spilled_subtrees & (1 << other_index) != 0 {
                    joblet = self.try_pop_spilled_joblet_at_priority(other_index, priority);

                    if !joblet.is_null() {
                        break;
                    }
                }
            }
        }

        Self::mark_removed(joblet);
        joblet
    }

    /// Raises up to `num_joblets` spilled joblets of a subtree by one priority, and returns how many it raised.
    pub(super) fn boost_spilled_joblets_in_subtree(
        &self,
        subtree_index: u32,
        priority: u32,
        num_joblets: u32,
    ) -> u32 {
        let subtree = self.subtree(subtree_index);

        // Try once, and skip this subtree when another thread holds the claim.
        if !Self::try_claim_spill_lists(subtree) {
            return 0;
        }

        let target_priority = priority - 1;

        // Put what the producers pushed at both priorities in order first.
        Self::move_spilled_joblets_to_drain_list(subtree, priority);
        Self::move_spilled_joblets_to_drain_list(subtree, target_priority);

        let drain_head = subtree.spill.drain_head(priority);
        let mut num_taken = 0;

        // SAFETY: the claim serializes the accesses to the drain lists.
        let chain_head = unsafe { drain_head.get() };

        if !chain_head.is_null() {
            let mut chain_tail = chain_head;

            // SAFETY: the joblets on the drain lists are alive, and ours under the claim.
            let mut link = unsafe { (*chain_tail).spill_link() };
            num_taken = 1;

            // Take a chain of the oldest joblets, up to the budget.
            while !link.next::<S::Handle>().is_null() && num_taken < num_joblets {
                chain_tail = link.next::<S::Handle>();

                // SAFETY: as above.
                link = unsafe { (*chain_tail).spill_link() };
                num_taken += 1;
            }

            // Unlink the chain from this priority, and terminate it.
            let next = link.next::<S::Handle>();

            // SAFETY: as above.
            unsafe {
                drain_head.set(next);

                if next.is_null() {
                    subtree.spill.drain_tail(priority).set(ptr::null_mut());
                }

                (*chain_tail).set_spill_link(SpillLink::new::<S::Handle>(
                    ptr::null_mut(),
                    link.tag::<S::Handle>(),
                ));
            }

            Self::append_to_drain_list(subtree, target_priority, chain_head, chain_tail);

            // Count them at the target first, so that the total never dips.
            self.increase_spilled_count(subtree, subtree_index, target_priority, num_taken);
            Self::decrease_spilled_count(subtree, priority, num_taken);
        }

        // Clear the spilled bit of this priority when it has no joblets left.
        // SAFETY: the claim serializes the accesses to the drain lists.
        if !Self::IS_SINGLE_SUBTREE && unsafe { drain_head.get() }.is_null() {
            self.clear_spilled_priority_bit(subtree, subtree_index, priority);
        }

        Self::release_spill_lists(subtree);
        num_taken
    }

    /// Returns the subtrees, or the domains, that may hold spilled joblets of a priority.
    #[inline(always)]
    pub(super) fn spilled_children(&self, priority: u32) -> u64 {
        if Self::IS_SINGLE_SUBTREE {
            u64::from(self.subtree(0).num_spilled(priority).load(Relaxed) != 0)
        } else {
            self.root().spilled_at(priority).load(Relaxed)
        }
    }

    /// Returns the subtrees of a domain that may hold spilled joblets of a priority. Clears the bit of the domain in
    /// the root when there are none.
    pub(super) fn spilled_subtrees_of_domain(&self, domain_index: u32, priority: u32) -> u64 {
        let spilled_subtrees = self
            .domain_spilled_mask(domain_index, priority)
            .load(Relaxed);

        if unlikely(spilled_subtrees == 0) {
            self.clear_spilled_top_bit(priority, domain_index);
        }

        spilled_subtrees
    }
}
