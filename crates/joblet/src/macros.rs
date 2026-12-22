// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

/// Checks an invariant when [`HAS_ASSERT_CHECKS`](crate::HAS_ASSERT_CHECKS) is set, and costs nothing otherwise.
///
/// A failed check is fatal, so it panics: past it, nothing about the tree is certain any longer.
macro_rules! joblet_assert {
    ($condition:expr, $message:literal) => {
        if $crate::HAS_ASSERT_CHECKS {
            assert!($condition, $message);
        }
    };
}

/// Runs a block once per priority in `$first..$num_priorities`, with the priority as a constant `$priority`.
///
/// The C++ library instantiates a template per step so that every compiler unrolls the walk and gives each
/// priority its own branches and immediate offsets. A macro does the same here: steps at or past
/// `$num_priorities` are dead code.
macro_rules! unroll_priorities {
    ($num_priorities:expr, $first:literal, |$priority:ident| $body:block) => {
        unroll_priorities!(@steps $num_priorities, $first, $priority, $body, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14)
    };
    (@steps $num_priorities:expr, $first:literal, $priority:ident, $body:block, $($step:literal)*) => {
        $(
            if const { $step >= $first && $step < $num_priorities } {
                const $priority: u32 = $step;
                $body
            }
        )*
    };
}

/// Declares a method that is out of line, and compiled once per [`InstructionSet`](crate::InstructionSet) that the
/// settings of a program ask for. Its body is the method after `=`, which must be `#[inline(always)]`: a function takes
/// on the target features of the one that it is inlined into.
macro_rules! per_instruction_set {
    (
        $(#[$meta:meta])*
        $visibility:vis fn $name:ident($($argument:ident: $type:ty),* $(,)?) $(-> $result:ty)? = $body:ident;
    ) => {
        $(#[$meta])*
        #[inline(always)]
        $visibility fn $name(&self, $($argument: $type),*) $(-> $result)? {
            #[inline(never)]
            fn compiled<const N: usize, S: TreeSettings>(tree: &Tree<N, S>, $($argument: $type),*) $(-> $result)? {
                tree.$body($($argument),*)
            }

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
            #[inline(never)]
            fn x86_64_v3<const N: usize, S: TreeSettings>(tree: &Tree<N, S>, $($argument: $type),*) $(-> $result)? {
                tree.$body($($argument),*)
            }

            #[cfg(target_arch = "aarch64")]
            #[target_feature(enable = "lse,rcpc")]
            #[inline(never)]
            fn aarch64_lse_rcpc<const N: usize, S: TreeSettings>(tree: &Tree<N, S>, $($argument: $type),*) $(-> $result)? {
                tree.$body($($argument),*)
            }

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if const { S::INSTRUCTION_SET.is_x86_64_v3() } {
                // SAFETY: whoever made this `InstructionSet` promised that the processor has these features.
                return unsafe { x86_64_v3(self, $($argument),*) };
            }

            #[cfg(target_arch = "aarch64")]
            if const { S::INSTRUCTION_SET.is_aarch64_lse_rcpc() } {
                // SAFETY: whoever made this `InstructionSet` promised that the processor has these features.
                return unsafe { aarch64_lse_rcpc(self, $($argument),*) };
            }

            compiled(self, $($argument),*)
        }
    };
}

/// Declares a settings type for a [`Tree`](crate::Tree).
///
/// Every item that is left out keeps the value of [`DefaultSettings`](crate::DefaultSettings).
///
/// ```
/// joblet::tree_settings! {
///     /// Settings of a render queue.
///     pub struct RenderSettings {
///         type Topology = joblet::SingleSubtree;
///         const DEFER_CACHED_LEAF_CLEAR: bool = false;
///     }
/// }
///
/// type RenderTree = joblet::Tree<4, RenderSettings>;
/// ```
#[macro_export]
macro_rules! tree_settings {
    ($(#[$meta:meta])* $visibility:vis struct $name:ident { $($body:tt)* }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug)]
        $visibility struct $name;

        $crate::tree_settings! {
            @munch $name
            [$crate::SingleDomain] [::core::ptr::NonNull<$crate::Joblet>] [$crate::NoIdleWake] []
            $($body)*
        }
    };
    (@munch $name:ident [$topology:ty] [$handle:ty] [$idle_wake:ty] [$($consts:tt)*]) => {
        impl $crate::TreeSettings for $name {
            type Topology = $topology;
            type Handle = $handle;
            type IdleWake = $idle_wake;
            $($consts)*
        }
    };
    (@munch $name:ident [$topology:ty] [$handle:ty] [$idle_wake:ty] [$($consts:tt)*] type Topology = $value:ty; $($rest:tt)*) => {
        $crate::tree_settings! { @munch $name [$value] [$handle] [$idle_wake] [$($consts)*] $($rest)* }
    };
    (@munch $name:ident [$topology:ty] [$handle:ty] [$idle_wake:ty] [$($consts:tt)*] type Handle = $value:ty; $($rest:tt)*) => {
        $crate::tree_settings! { @munch $name [$topology] [$value] [$idle_wake] [$($consts)*] $($rest)* }
    };
    (@munch $name:ident [$topology:ty] [$handle:ty] [$idle_wake:ty] [$($consts:tt)*] type IdleWake = $value:ty; $($rest:tt)*) => {
        $crate::tree_settings! { @munch $name [$topology] [$handle] [$value] [$($consts)*] $($rest)* }
    };
    (@munch $name:ident [$topology:ty] [$handle:ty] [$idle_wake:ty] [$($consts:tt)*] const $setting:ident: $type:ty = $value:expr; $($rest:tt)*) => {
        $crate::tree_settings! {
            @munch $name [$topology] [$handle] [$idle_wake] [$($consts)* const $setting: $type = $value;] $($rest)*
        }
    };
}
