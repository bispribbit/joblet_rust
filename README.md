<p align="center">
  <img src="https://raw.githubusercontent.com/nfrechette/joblet/6c8ee33ae0a0b4941da4db39301c1a30f1908852/docs/images/joblet_banner.jpg" alt="Joblet" width="720" />
</p>

> **Credit where it is due.** Joblet is the work of [Nicholas Frechette](https://github.com/nfrechette) and the contributors of [nfrechette/joblet](https://github.com/nfrechette/joblet). The design, the algorithms, the protocols, the tests, the examples and most of the text of this page are theirs. This repository is a port of their C++ library, v1.0.0, to native Rust. If you write C++, use the original. For how and why any of it works, read [their documentation](https://nfrechette.github.io/joblet/), which holds for this port too.

[![Rust](https://github.com/bispribbit/joblet_rust/actions/workflows/rust.yml/badge.svg)](https://github.com/bispribbit/joblet_rust/actions/workflows/rust.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

# Joblet Framework, in Rust

Joblet is a portable, `no_std` task scheduler for real-time applications on **64-bit platforms**. It uses the atomics of `core` with no OS scheduler dependency and no external runtime dependencies.

Joblet schedules work, and your application runs it. Each `Joblet` stores one internal state word and no payload, callback, or allocator hook. You embed `Joblet` in your own job type, submit it to a `Tree`, and run it yourself when `try_remove` returns its pointer.

The port has no bindings to the C++ library. On the same operations it returns the same joblets in the same order, and [it runs at the same speed](#performance).

## Philosophy

Joblet follows five design rules for easy integration into game engines and real-time systems:

* **100% Rust:** No C++ compiler and no build script. An optional crate (`joblet_dispatch`) adds run-time multi-ISA dispatch for ARM64 and x86-64.
* **Portable across 64-bit platforms:** The core crate relies only on `core::sync::atomic` on 64-bit targets (`x86-64` and `ARM64`).
* **Zero runtime dependencies:** The `joblet` crate depends on nothing, and not on `std`.
* **Caller-owned lifecycle:** Your application controls job memory, buffer allocation, thread pools, and dispatch. The tree never allocates after its creation, and never copies or invokes a joblet.
* **Priority and topology control:** Configure 1 to 15 priorities as a const generic argument. Group up to 4096 subtrees into cache-aware domains and steer steals with bitmasks.

## Documentation

Of this port:

* [Examples](crates/joblet/examples) -- The 13 examples of joblet, from basic single-threaded dispatch to worker pools, idle wake, boost heartbeats, and multi-domain trees.
* [Porting notes](docs/PORTING.md) -- What differs from C++, what is left out, and what to look at when you change the hot paths.

Of the C++ library, with its names and its measurements:

* [Implementation details](https://github.com/nfrechette/joblet/blob/6c8ee33ae0a0b4941da4db39301c1a30f1908852/docs/details/README.md) -- Invariants, memory order, cache-line layout, and internal protocols.
* [Benchmarks](https://github.com/nfrechette/joblet/blob/6c8ee33ae0a0b4941da4db39301c1a30f1908852/docs/benchmark.md) -- Methodology, hardware profiles, and measurements against oneTBB and Work Contracts.
* [Prior art](https://github.com/nfrechette/joblet/blob/6c8ee33ae0a0b4941da4db39301c1a30f1908852/docs/prior_art.md) -- Comparison with Work Contracts, ClickHouse Silk, Grand Central Dispatch, and oneTBB.

## Quick start

The crates are not on crates.io. Add joblet from this repository:

```toml
[dependencies]
joblet = { git = "https://github.com/bispribbit/joblet_rust" }
```

Create one `ThreadContext` per worker thread:

```rust
use core::ptr::NonNull;
use joblet::{Joblet, Priority, ThreadContext, Tree};

#[repr(C)]
struct Job {
    joblet: Joblet, // first, so that a pointer to one is a pointer to the other
    run: fn(&Job),
}

let num_threads = 8;
let job = Job { joblet: Joblet::new(), run: |_job| { /* run work */ } };

// 4 priorities: 0 (highest) to 3 (lowest), and one subtree per worker thread.
let tree: Tree<4> = Tree::new(num_threads).expect("a tree has 1 to 64 subtrees");
let mut context = ThreadContext::new(&tree); // one context per thread, never shared

// The pointer comes from the whole job, not from its field.
let joblet = NonNull::from(&job).cast();
// SAFETY: the job outlives its stay in the tree, does not move, and is added once.
unsafe { tree.add(&mut context, joblet, Priority::Normal.into()) };

while let Some(next) = tree.try_remove(&mut context) {
    // SAFETY: every joblet of this tree is the first field of a job.
    let work = unsafe { next.cast::<Job>().as_ref() };
    (work.run)(work);
}
```

A context gives its cached free entries back when it is dropped, and the borrow checker makes sure that the tree is still there. `add` and `add_batch` are the unsafe operations: you promise that the job stays alive and in place until it comes back.

Read [the examples](crates/joblet/examples) for multi-threaded pools, caller-owned buffer placement (`Tree::new_in`), and steal masks:

```sh
cargo run --release -p joblet --example render_thread_and_workers
```

This repository builds for x86-64-v3, as the C++ library does with `-isa v3`. That does not carry over to a program that depends on the crates: set `target-cpu` there, or use `joblet_dispatch`.

## Priority design

A user-space scheduler cannot preempt a task on a core; only the OS kernel can. User-space schedulers therefore choose between two models:

* **One worker pool per priority:** Each priority runs at its own OS thread priority. The kernel provides involuntary preemption and priority-inversion boosts. However, the process holds many more threads than cores and pays context switches, cache eviction, and expensive wakeups.
* **One worker pool with per-priority queues:** Thread count matches core count with no kernel calls on dispatch. Preemption is cooperative, and naive per-thread queues require a linear scan across threads and priorities on every removal.

Joblet uses the single-pool model and replaces the linear scan with hierarchical 64-bit bitmasks (one mask per priority at each tree level). A removal inspects the root masks and descends directly to available work.

To bound starvation without hot-path overhead, a heartbeat thread can call `boost_n` to raise work one level at a time (never into priority `0`). Long tasks can also poll `contains_below` to yield; see [boost.md](https://github.com/nfrechette/joblet/blob/6c8ee33ae0a0b4941da4db39301c1a30f1908852/docs/details/boost.md). Alternatively, set `STARVED_REMOVAL_PERIOD` so workers periodically serve lower priorities whenever priority `0` is empty; see [starved_removal.md](https://github.com/nfrechette/joblet/blob/6c8ee33ae0a0b4941da4db39301c1a30f1908852/docs/details/starved_removal.md).

## Supported platforms

Joblet requires a **64-bit platform**. Continuous integration tests:

* **Linux x64:** x86-64-v3 and baseline (Debug and Release)
* **Linux ARM64:** baseline, and with LSE and RCpc (Debug and Release)
* **macOS ARM64** and **Windows x64 and ARM64** (Debug and Release)
* **Compiled only:** Android ARM64 and x64, iOS, macOS x64, and bare metal
* **Same results as C++:** 5.5 million random operations on 16 kinds of trees, hashed and compared with the C++ library built with GCC and Clang, on Linux x64 and ARM64
* **Verification:** Miri, TSan, ASan, and the GenMC models of joblet ported to [loom](https://github.com/tokio-rs/loom)

## Performance

Measured against the C++ library on the same machine: the tables are being made with [`scripts/compare.py`](scripts/compare.py).

## Build and test

```sh
cargo test --release --workspace
cargo run --release -p joblet_bench -- bench
```

[docs/PORTING.md](docs/PORTING.md) lists the tests of joblet that have no equivalent here, and why.

## License

MIT, like joblet. The copyright notice of joblet is in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
