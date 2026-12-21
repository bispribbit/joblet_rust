//! Validation and measurement of the Rust work tree against the C++ library.
//!
//! - `joblet_bench trace [name] [every]` runs the same random operations as `cpp_reference trace` on one thread and
//!   prints a hash of everything the tree returned, per kind of tree. With `every`, it prints the hash on the way too.

mod trace;

use anyhow::bail;

fn main() -> anyhow::Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();

    match arguments.as_slice() {
        ["trace"] => trace::run("", 0),
        ["trace", name] => trace::run(name, 0),
        ["trace", name, every] => trace::run(name, every.parse()?),
        _ => bail!("usage: joblet_bench trace [name] [every]"),
    }

    Ok(())
}
