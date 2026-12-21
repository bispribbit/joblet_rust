//! Port of `tests/sources/test_joblet_tree_tags.cpp`.
//!
//! The tag of a joblet comes back with it whatever its way through the tree: as a resident, over the spill lists, by an
//! eviction, by a boost, or in a bulk steal.
//!
//! Not ported: a null `joblet_ptr_t`, because a [`JobletPtr`] is never null, and the static assertions that raw and
//! tagged pointers do not convert into each other, because Rust has no such conversions.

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

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use common::{Joblets, NUM_PRIORITIES, NUM_TEST_JOBLETS, TestTree, add, add_batch, flushed_stats};
use joblet::{
    BoostContext, Joblet, JobletPtr, MAX_TAG, NoIdleWake, Priority, SingleDomain, ThreadContext,
    Tree, TreeSettings, tree_settings,
};

/// Settings with tags.
trait TaggedSettings:
    TreeSettings<Topology = SingleDomain, Handle = JobletPtr, IdleWake = NoIdleWake>
{
}

impl<S> TaggedSettings for S where
    S: TreeSettings<Topology = SingleDomain, Handle = JobletPtr, IdleWake = NoIdleWake>
{
}

/// Declares settings with the defaults, and the same settings with every option flipped.
macro_rules! settings_and_flipped {
    ($name:ident, $flipped:ident { $($body:tt)* }) => {
        tree_settings! {
            struct $name { $($body)* }
        }
        tree_settings! {
            struct $flipped {
                $($body)*
                const FREE_ENTRY_RELEASE_CACHE: bool = false;
                const FREE_ENTRY_CACHE_BY_POINTER: bool =
                    !<common::Defaults as TreeSettings>::FREE_ENTRY_CACHE_BY_POINTER;
                const DEFER_CACHED_LEAF_CLEAR: bool = false;
                const SPLIT_DRAIN: bool = false;
                const RELAXED_PRIORITY_WALK: bool =
                    !<common::Defaults as TreeSettings>::RELAXED_PRIORITY_WALK;
                const CONTEXT_VALIDATION: joblet::ContextValidation =
                    <common::NoValidateContext as TreeSettings>::CONTEXT_VALIDATION;
            }
        }
    };
}

settings_and_flipped! {
    Tagged, TaggedFlipped {
        type Handle = JobletPtr;
    }
}

/// Runs every `fn name<S>()` with the default settings and with the flipped ones.
macro_rules! settings_tests {
    ([$defaults:ident, $flipped:ident] $($name:ident),* $(,)?) => {
        $(
            mod $name {
                #[test]
                fn defaults() {
                    super::$name::<super::$defaults>();
                }

                #[test]
                fn flipped() {
                    super::$name::<super::$flipped>();
                }
            }
        )*
    };
}

settings_tests! {
    [Tagged, TaggedFlipped]
    returns_each_joblet_with_its_tag,
    returns_each_joblet_with_its_tag_from_a_masked_removal,
    returns_each_joblet_of_a_batch_with_its_tag,
    keeps_the_tags_of_spilled_and_evicted_joblets,
    keeps_the_tags_of_spilled_joblets_that_a_boost_moves,
    keeps_the_tags_of_joblets_that_a_bulk_steal_moves,
}

type TaggedTree<S> = TestTree<S>;

// The descent returns a handle in one register, which its tail calls need.
const _: () = assert!(size_of::<Option<JobletPtr>>() == size_of::<*mut Joblet>());

/// The tag of a joblet follows from its index, so that every removal can check it.
const fn tag_for(index: u32) -> u32 {
    index % (MAX_TAG + 1)
}

fn tagged(joblets: &Joblets, index: u32) -> JobletPtr {
    JobletPtr::new(joblets.get(index), tag_for(index))
}

/// Returns the index of a removed joblet, and checks its tag.
fn index_with_tag(joblets: &Joblets, joblet: JobletPtr) -> u32 {
    let index = joblets.index_of(joblet.joblet());
    assert_eq!(joblet.tag(), tag_for(index), "the tag of joblet {index}");
    index
}

fn assert_each_removed_once(mut removed: Vec<u32>, num_joblets: u32) {
    assert_eq!(removed.len(), num_joblets as usize, "removed joblets");

    removed.sort_unstable();
    assert!(
        removed.into_iter().eq(0..num_joblets),
        "a joblet came back twice, and another one never"
    );
}

/// Drains the tree, and checks that every joblet comes back once, with its tag.
fn drain<S: TaggedSettings>(
    tree: &TaggedTree<S>,
    context: &mut ThreadContext<'_, NUM_PRIORITIES, S>,
    joblets: &Joblets,
) {
    let removed = core::iter::from_fn(|| tree.try_remove(context))
        .map(|joblet| index_with_tag(joblets, joblet))
        .collect();

    assert_each_removed_once(removed, joblets.len());
}

#[test]
fn joblet_ptr_holds_a_joblet_and_a_tag() {
    let joblets = Joblets::new(1);
    let joblet = joblets.get(0);

    for tag in 0..=MAX_TAG {
        let tagged = JobletPtr::new(joblet, tag);

        assert_eq!(tagged.joblet(), joblet);
        assert_eq!(tagged.tag(), tag);
    }

    assert_eq!(JobletPtr::new(joblet, 3), JobletPtr::new(joblet, 3));
    assert_ne!(JobletPtr::new(joblet, 3), JobletPtr::new(joblet, 4));
}

fn returns_each_joblet_with_its_tag<S: TaggedSettings>() {
    let joblets = Joblets::new(NUM_TEST_JOBLETS);
    let tree = TaggedTree::<S>::new(1).unwrap();
    let mut context = ThreadContext::new(&tree);

    for index in 0..NUM_TEST_JOBLETS {
        let priority = index % NUM_PRIORITIES as u32;
        add(&tree, &mut context, tagged(&joblets, index), priority);
    }

    drain(&tree, &mut context, &joblets);
    assert_eq!(tree.stats().num_total_joblets, 0);
}

fn returns_each_joblet_with_its_tag_from_a_masked_removal<S: TaggedSettings>() {
    let joblets = Joblets::new(NUM_TEST_JOBLETS);
    let tree = TaggedTree::<S>::new(2).unwrap();
    let mut contexts = [0, 1].map(|index| ThreadContext::with_subtree(&tree, index));

    // Half of the joblets are in the other subtree, so that the masked removals also steal.
    for index in 0..NUM_TEST_JOBLETS {
        let context = &mut contexts[(index % 2) as usize];
        let priority = index % NUM_PRIORITIES as u32;
        add(&tree, context, tagged(&joblets, index), priority);
    }

    let removed = core::iter::from_fn(|| {
        tree.try_remove_masked(
            &mut contexts[0],
            TaggedTree::<S>::ALL_PRIORITIES_MASK,
            TaggedTree::<S>::ALL_SUBTREES_MASK,
        )
    })
    .map(|joblet| index_with_tag(&joblets, joblet))
    .collect();

    assert_each_removed_once(removed, NUM_TEST_JOBLETS);
}

fn returns_each_joblet_of_a_batch_with_its_tag<S: TaggedSettings>() {
    // More than a leaf, so that a batch spans several of them.
    const BATCH_SIZE: usize = 100;

    let joblets = Joblets::new(NUM_TEST_JOBLETS);
    let tree = TaggedTree::<S>::new(1).unwrap();
    let mut context = ThreadContext::new(&tree);

    let handles: Vec<_> = (0..NUM_TEST_JOBLETS)
        .map(|index| tagged(&joblets, index))
        .collect();

    for (batch_index, batch) in (0..).zip(handles.chunks(BATCH_SIZE)) {
        let priority = batch_index % NUM_PRIORITIES as u32;
        add_batch(&tree, &mut context, batch, priority);
    }

    drain(&tree, &mut context, &joblets);
}

fn keeps_the_tags_of_spilled_and_evicted_joblets<S: TaggedSettings>() {
    const NUM_SPILLED_LOW_JOBLETS: u32 = 300;
    const NUM_NORMAL_JOBLETS: u32 = 50;

    let num_low_joblets = TaggedTree::<S>::NUM_JOBLETS_PER_SUBTREE + NUM_SPILLED_LOW_JOBLETS;

    let joblets = Joblets::new(num_low_joblets + NUM_NORMAL_JOBLETS);
    let tree = TaggedTree::<S>::new(1).unwrap();
    let mut context = ThreadContext::new(&tree);

    // The last low joblets spill, and every normal one evicts a low one: their tags move into the state words of the
    // joblets, and back into entries during the drain.
    for index in 0..joblets.len() {
        let priority = if index < num_low_joblets {
            Priority::Low
        } else {
            Priority::Normal
        };
        add(
            &tree,
            &mut context,
            tagged(&joblets, index),
            priority.into(),
        );
    }

    let stats = tree.stats();
    assert_eq!(
        stats.num_spilled_joblets,
        NUM_SPILLED_LOW_JOBLETS + NUM_NORMAL_JOBLETS
    );
    assert_eq!(stats.num_total_joblets, joblets.len());

    drain(&tree, &mut context, &joblets);

    let stats = flushed_stats(&tree, &mut [&mut context]);
    assert_eq!(stats.num_total_joblets, 0);
    assert_eq!(stats.num_spilled_joblets, 0);
    assert_eq!(stats.num_free_entries, tree.capacity());
}

fn keeps_the_tags_of_spilled_joblets_that_a_boost_moves<S: TaggedSettings>() {
    const NUM_SPILLED_LOW_JOBLETS: u32 = 200;

    let num_resident = TaggedTree::<S>::NUM_JOBLETS_PER_SUBTREE;
    let num_low_joblets = num_resident + NUM_SPILLED_LOW_JOBLETS;

    let joblets = Joblets::new(num_low_joblets + 1);
    let tree = TaggedTree::<S>::new(1).unwrap();
    let mut context = ThreadContext::new(&tree);
    let mut boost_context = BoostContext::new(&tree);

    for index in 0..num_low_joblets {
        let joblet = tagged(&joblets, index);
        add(&tree, &mut context, joblet, Priority::Low.into());
    }

    // A boost only raises work that waits behind more important work.
    let urgent = tagged(&joblets, num_low_joblets);
    add(&tree, &mut context, urgent, Priority::Realtime.into());

    // The budget covers more than the residents, so the boost also relinks a part of the spill list.
    assert!(tree.boost_n(&mut boost_context, num_resident + 100) > num_resident);

    drain(&tree, &mut context, &joblets);
}

/// Sets the flag when the thread that holds it panics, so that the others stop to wait for its removals.
struct AbortOnPanic<'a>(&'a AtomicBool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

fn keeps_the_tags_of_joblets_that_a_bulk_steal_moves<S: TaggedSettings>() {
    // A lost reservation arms a bulk steal, so it takes several thieves that start together.
    const NUM_THIEVES: u32 = 3;

    let num_joblets = 64 * S::NUM_JOBLETS_PER_LEAF_NODE;

    let joblets = Joblets::new(num_joblets);
    let tree: Tree<NUM_PRIORITIES, S> = Tree::new(NUM_THIEVES + 1).unwrap();
    let mut producer_context = ThreadContext::with_subtree(&tree, 0);

    for index in 0..num_joblets {
        let joblet = tagged(&joblets, index);
        add(
            &tree,
            &mut producer_context,
            joblet,
            Priority::Normal.into(),
        );
    }

    let num_ready = AtomicU32::new(0);
    let num_removed = AtomicU32::new(0);
    let is_aborted = AtomicBool::new(false);

    let steal = |subtree_index| {
        let _abort_on_panic = AbortOnPanic(&is_aborted);
        let mut context = ThreadContext::with_subtree(&tree, subtree_index);
        let mut removed = Vec::new();

        num_ready.fetch_add(1, Ordering::Release);
        while num_ready.load(Ordering::Acquire) != NUM_THIEVES {
            std::thread::yield_now();
        }

        while num_removed.load(Ordering::Acquire) != num_joblets
            && !is_aborted.load(Ordering::Relaxed)
        {
            if let Some(joblet) = tree.try_remove(&mut context) {
                num_removed.fetch_add(1, Ordering::Release);
                removed.push(index_with_tag(&joblets, joblet));
            }
        }

        removed
    };

    let removed = std::thread::scope(|scope| {
        #[expect(
            clippy::needless_collect,
            reason = "all thieves have to start before the first join"
        )]
        let thieves: Vec<_> = (1..=NUM_THIEVES)
            .map(|subtree_index| scope.spawn(move || steal(subtree_index)))
            .collect();

        thieves
            .into_iter()
            .flat_map(|thief| thief.join().unwrap())
            .collect()
    });

    assert_each_removed_once(removed, num_joblets);
}
