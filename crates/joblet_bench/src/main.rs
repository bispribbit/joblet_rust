// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Validation and measurement of the Rust work tree against the C++ library.
//!
//! - `joblet_bench trace [name] [every]` runs the same random operations as `cpp_reference trace` on one thread and
//!   prints a hash of everything the tree returned, per kind of tree. With `every`, it prints the hash on the way too.
//! - `joblet_bench bench [filter] [seconds]` measures the rows whose name contains the filter, or the one row of the name
//!   after `=`, like `cpp_reference bench`. `scripts/compare.py` runs the two in turns and compares them.

mod bench;
mod trace;

use anyhow::bail;

fn main() -> anyhow::Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();

    match arguments.as_slice() {
        ["trace"] => trace::run("", 0),
        ["trace", name] => trace::run(name, 0),
        ["trace", name, every] => trace::run(name, every.parse()?),
        ["bench", rest @ ..] if rest.len() <= 2 => bench::run(&bench::Options {
            filter: rest.first().copied().unwrap_or_default(),
            min_seconds: rest.get(1).map_or(Ok(0.05), |seconds| seconds.parse())?,
        })?,
        _ => bail!("usage: joblet_bench trace [name] [every] | bench [filter] [seconds]"),
    }

    Ok(())
}
