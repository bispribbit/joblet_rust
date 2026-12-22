// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

use core::fmt;
use core::marker::PhantomPinned;
use core::ptr::{self, NonNull};

use crate::sync::{AtomicPtr, Relaxed, Release};

/// The intrusive node of a work item.
///
/// Embed one in your job, as its first field with `#[repr(C)]` so that a pointer to one converts to a pointer to the
/// other, and hand its address to [`Tree::add`](crate::Tree::add). The tree stores no payload and no callback, so every
/// job stays as small as possible: your removal loop converts the pointer back and runs the job as it likes, directly,
/// through a function pointer, or through a trait object.
///
/// Make the pointer from the job, not from its field: a pointer made from a reference to the joblet may only be used
/// for the joblet, and turning it back into one to the job is undefined behavior.
///
/// ```
/// use core::ptr::NonNull;
/// use joblet::Joblet;
///
/// #[repr(C)]
/// struct Job {
///     joblet: Joblet,
///     input: u32,
/// }
///
/// let job = Job { joblet: Joblet::new(), input: 3 };
/// let joblet: NonNull<Joblet> = NonNull::from(&job).cast(); // Not `NonNull::from(&job.joblet)`.
///
/// // What a removal loop does with the joblet that it got.
/// // SAFETY: the pointer comes from a `Job` that is alive and that nobody changes.
/// let job = unsafe { joblet.cast::<Job>().as_ref() };
/// assert_eq!(job.input, 3);
/// ```
///
/// A joblet must stay at its address, alive, from the add until the removal that returns it. It must not be added again
/// in between.
#[repr(C, align(8))]
pub struct Joblet {
    /// Null outside a tree, 1 while resident (with assert checks only), or the link of a spill list.
    ///
    /// The link holds the address of the next spilled joblet, with bit 0 set. With tags, bits 0 to 2 hold the tag of
    /// this joblet instead while it is spilled.
    state: AtomicPtr<Self>,
    _pinned: PhantomPinned,
}

impl Joblet {
    /// Marks a joblet that is in a tree, and terminates or tags the links of an untagged spill list.
    ///
    /// Bit 0 is free for this because a joblet is aligned to 8. Masking it off gives the next spilled joblet. A joblet
    /// that is not spilled masks to null, just like the tail of a spill list.
    const ADDED: usize = 1;

    /// Terminates a tagged spill list: with tag 0, a null link would read as "not added".
    ///
    /// Bits 0 to 2 hold the tag, so this is the first address above them. It is never the address of a joblet.
    const TAGGED_SPILL_END: usize = 8;

    /// Creates a joblet that is in no tree.
    #[inline]
    #[cfg(not(loom))]
    pub const fn new() -> Self {
        Self {
            state: AtomicPtr::new(ptr::null_mut()),
            _pinned: PhantomPinned,
        }
    }

    /// Creates a joblet that is in no tree.
    #[cfg(loom)]
    pub fn new() -> Self {
        Self {
            state: AtomicPtr::new(ptr::null_mut()),
            _pinned: PhantomPinned,
        }
    }

    /// Claims the joblet for a tree. Returns false if it is already in one. Only assert checks use this.
    #[inline]
    pub(crate) fn try_mark_added(&self) -> bool {
        self.state
            .compare_exchange(
                ptr::null_mut(),
                ptr::without_provenance_mut(Self::ADDED),
                Relaxed,
                Relaxed,
            )
            .is_ok()
    }

    /// Lets the joblet be added again.
    #[inline]
    pub(crate) fn mark_not_added(&self) {
        self.state.store(ptr::null_mut(), Release);
    }

    /// Links a spilled joblet to its successor, null at the end of a list.
    ///
    /// Relaxed: a release CAS or the spill claim publishes the link.
    #[inline(always)]
    pub(crate) fn set_spill_link(&self, link: SpillLink) {
        self.state.store(link.0, Relaxed);
    }

    /// Reads the link of a spilled joblet. The caller holds the spill claim of the list.
    #[inline(always)]
    pub(crate) fn spill_link(&self) -> SpillLink {
        SpillLink(self.state.load(Relaxed))
    }
}

impl Default for Joblet {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Joblet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Joblet").finish_non_exhaustive()
    }
}

/// The state word of a spilled joblet: the address of its successor, and its tag in the low bits.
///
/// Without tags, the conversions to and from a tag do nothing.
#[derive(Clone, Copy)]
pub struct SpillLink(*mut Joblet);

impl SpillLink {
    /// Links to `next`, or ends the list when it is null.
    #[inline(always)]
    pub(crate) fn new<H: Handle>(next: *mut Joblet, tag: u32) -> Self {
        if H::IS_TAGGED {
            let next = if next.is_null() {
                ptr::without_provenance_mut(Joblet::TAGGED_SPILL_END)
            } else {
                next
            };
            Self(next.map_addr(|address| address | tag as usize))
        } else {
            Self(next.map_addr(|address| address | Joblet::ADDED))
        }
    }

    /// Returns the successor, or null at the end of the list.
    #[inline(always)]
    pub(crate) fn next<H: Handle>(self) -> *mut Joblet {
        if H::IS_TAGGED {
            let next = without_tag(self.0);
            if next.addr() == Joblet::TAGGED_SPILL_END {
                ptr::null_mut()
            } else {
                next
            }
        } else {
            self.0.map_addr(|address| address & !Joblet::ADDED)
        }
    }

    /// Returns the tag of the joblet that holds this link, 0 without tags.
    #[inline(always)]
    pub(crate) fn tag<H: Handle>(self) -> u32 {
        if H::IS_TAGGED { tag_of(self.0) } else { 0 }
    }
}

/// The number of bits of a tag, see [`JobletPtr`].
pub const NUM_TAG_BITS: u32 = 3;

/// The largest tag, see [`JobletPtr`].
pub const MAX_TAG: u32 = (1 << NUM_TAG_BITS) - 1;

#[inline(always)]
fn without_tag(raw: *mut Joblet) -> *mut Joblet {
    raw.map_addr(|address| address & !(MAX_TAG as usize))
}

#[inline(always)]
fn tag_of(raw: *mut Joblet) -> u32 {
    (raw.addr() & MAX_TAG as usize) as u32
}

/// The address of a joblet with a tag of three bits, for trees whose settings use it as their
/// [`Handle`](crate::TreeSettings::Handle).
///
/// The tag comes back from the removal, for example to select what kind of job to run. It rides in the low bits of
/// the address and takes no storage in the [`Joblet`]:
///
/// ```text
/// tree.add(&mut context, JobletPtr::new(job, KIND_RENDER), priority);
///
/// while let Some(joblet) = tree.try_remove(&mut context) {
///     dispatch_by_kind(joblet.tag(), joblet.joblet());
/// }
/// ```
///
/// This is a transparent wrapper of a pointer that is not null, so an empty removal is a null pointer, and a removal
/// returns either in a register. A result that passes through memory would break the tail calls of the removals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct JobletPtr(NonNull<Joblet>);

impl JobletPtr {
    /// Packs the address of a joblet with a tag. There is no default tag.
    ///
    /// # Panics
    /// If `tag` is larger than [`MAX_TAG`], or if the address is not aligned.
    #[inline]
    pub fn new(joblet: NonNull<Joblet>, tag: u32) -> Self {
        assert!(tag <= MAX_TAG, "a tag holds three bits");
        assert!(joblet.is_aligned(), "a joblet must be aligned");

        Self(joblet.map_addr(|address| address | tag as usize))
    }

    /// Returns the address of the joblet, without the tag.
    #[inline]
    pub fn joblet(self) -> NonNull<Joblet> {
        // SAFETY: `new` got an aligned address that is not null, so clearing the tag gives it back.
        unsafe { NonNull::new_unchecked(without_tag(self.0.as_ptr())) }
    }

    /// Returns the tag.
    #[inline]
    pub fn tag(self) -> u32 {
        tag_of(self.0.as_ptr())
    }
}

mod sealed {
    use super::{JobletPtr, NonNull};

    pub trait Sealed {}
    impl Sealed for NonNull<super::Joblet> {}
    impl Sealed for JobletPtr {}
}

/// What a tree takes and returns: `NonNull<Joblet>`, or [`JobletPtr`] to carry a tag along.
pub trait Handle: sealed::Sealed + Copy + 'static {
    #[doc(hidden)]
    const IS_TAGGED: bool;

    #[doc(hidden)]
    fn into_raw(self) -> *mut Joblet;

    #[doc(hidden)]
    fn from_raw(raw: *mut Joblet) -> Option<Self>;

    /// Returns the address of the joblet behind a raw handle.
    #[doc(hidden)]
    #[inline(always)]
    fn joblet_of(raw: *mut Joblet) -> *mut Joblet {
        if Self::IS_TAGGED {
            without_tag(raw)
        } else {
            raw
        }
    }

    #[doc(hidden)]
    #[inline(always)]
    fn tag_of(raw: *mut Joblet) -> u32 {
        if Self::IS_TAGGED { tag_of(raw) } else { 0 }
    }

    /// Rebuilds the raw handle of a spilled joblet.
    #[doc(hidden)]
    #[inline(always)]
    fn with_tag(joblet: *mut Joblet, tag: u32) -> *mut Joblet {
        if Self::IS_TAGGED {
            joblet.map_addr(|address| address | tag as usize)
        } else {
            joblet
        }
    }
}

impl Handle for NonNull<Joblet> {
    const IS_TAGGED: bool = false;

    #[inline(always)]
    fn into_raw(self) -> *mut Joblet {
        self.as_ptr()
    }

    #[inline(always)]
    fn from_raw(raw: *mut Joblet) -> Option<Self> {
        Self::new(raw)
    }
}

impl Handle for JobletPtr {
    const IS_TAGGED: bool = true;

    #[inline(always)]
    fn into_raw(self) -> *mut Joblet {
        self.0.as_ptr()
    }

    #[inline(always)]
    fn from_raw(raw: *mut Joblet) -> Option<Self> {
        NonNull::new(raw).map(Self)
    }
}
