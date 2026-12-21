/// Checks an invariant when [`HAS_ASSERT_CHECKS`](crate::HAS_ASSERT_CHECKS) is set, and costs nothing otherwise.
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
