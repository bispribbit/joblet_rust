// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

use std::sync::OnceLock;

/// The processor features that decide between the builds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFeatures {
    /// The LSE atomics of `AArch64`, from `ARMv8.1`.
    pub arm_lse: bool,
    /// The `RCpc` acquire loads of `AArch64`, an option from `ARMv8.2` and part of `ARMv8.3`.
    pub arm_rcpc: bool,
    /// The instructions of x86-64-v3 that the tree uses: AVX2, BMI1, BMI2, LZCNT and POPCNT.
    pub x86_64_v3: bool,
}

impl CpuFeatures {
    /// Reads the features of this processor. AVX2 only counts if the operating system saves the wide registers too.
    pub fn detect() -> Self {
        Self {
            #[cfg(target_arch = "aarch64")]
            arm_lse: std::arch::is_aarch64_feature_detected!("lse"),
            #[cfg(target_arch = "aarch64")]
            arm_rcpc: std::arch::is_aarch64_feature_detected!("rcpc"),
            #[cfg(target_arch = "x86_64")]
            x86_64_v3: std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
                && std::arch::is_x86_feature_detected!("lzcnt")
                && std::arch::is_x86_feature_detected!("popcnt"),
            ..Self::default()
        }
    }

    /// Returns true when every feature of `required` is there.
    pub const fn has(self, required: Self) -> bool {
        (self.arm_lse || !required.arm_lse)
            && (self.arm_rcpc || !required.arm_rcpc)
            && (self.x86_64_v3 || !required.x86_64_v3)
    }
}

/// The instructions that a tree is compiled for. Both topologies of a build use the same ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Build {
    /// What the program is compiled for, so it runs on every processor that runs the program.
    Portable,
    /// A higher level, see the table of the [crate]. The same code as [`Build::Portable`] on another architecture.
    Fast,
}

impl Build {
    /// Returns the fastest build that this processor runs. Detects the features on the first call alone.
    pub fn selected() -> Self {
        static SELECTED: OnceLock<Build> = OnceLock::new();

        *SELECTED.get_or_init(|| Self::select(CpuFeatures::detect()))
    }

    /// Returns the fastest build that a processor with these features runs.
    pub const fn select(features: CpuFeatures) -> Self {
        if features.has(Self::Fast.required_features()) {
            Self::Fast
        } else {
            Self::Portable
        }
    }

    /// Returns the features without which this build does not run: it would stop at an illegal instruction.
    pub const fn required_features(self) -> CpuFeatures {
        let is_fast = matches!(self, Self::Fast);

        CpuFeatures {
            arm_lse: is_fast && cfg!(target_arch = "aarch64"),
            arm_rcpc: is_fast && cfg!(target_arch = "aarch64"),
            x86_64_v3: is_fast && cfg!(target_arch = "x86_64"),
        }
    }

    /// Returns true when this processor runs the build.
    pub fn is_supported(self) -> bool {
        matches!(self, Self::Portable) || matches!(Self::selected(), Self::Fast)
    }

    /// Returns the name of the build: `portable` or `fast`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Fast => "fast",
        }
    }
}
