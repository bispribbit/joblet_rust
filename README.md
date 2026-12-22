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

Rust runs at the speed of the C++ library, on one thread and on several. These are averages over 42 kinds of operations on one thread, and 14 workloads at two or more thread counts. Below 1, Rust is faster:

| Rust / C++, geometric mean of all rows | One thread | Several threads |
| --- | ---: | ---: |
| Linux x64, clang++ | 0.96 | 0.97 |
| Linux x64, g++ | 1.02 | 0.99 |
| Linux ARM64, clang++ | 0.98 | 1.00 |
| Linux ARM64, g++ | 0.96 | 0.99 |
| Windows x64, clang-cl | 0.93 | 0.99 |
| Windows x64, MSVC | 0.85 | 0.91 |
| macOS ARM64, Apple clang++ | 1.00 | 1.01 |

Median times on Linux, on one thread:

| ns per operation | x64: g++ | clang++ | **Rust** | ARM64: g++ | clang++ | **Rust** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Add | 10.27 | 10.60 | **10.00** | 9.40 | 8.80 | **8.41** |
| Add a batch of 64, per joblet | 2.01 | 1.77 | **1.69** | 2.48 | 2.15 | **2.03** |
| Add, then remove | 19.89 | 20.84 | **19.83** | 18.28 | 18.30 | **18.28** |
| Remove, hit | 12.30 | 13.25 | **12.36** | 14.61 | 14.52 | **14.37** |
| Remove, miss | 2.05 | 2.33 | **2.33** | 2.39 | 2.38 | **2.38** |
| Remove with a mask, hit | 12.28 | 13.28 | **12.45** | 10.94 | 10.06 | **10.07** |
| Add to a full subtree, evicting | 46.79 | 48.40 | **45.94** | 44.01 | 45.24 | **40.97** |
| Add to a full subtree, spilling | 32.42 | 32.46 | **31.10** | 35.68 | 35.03 | **34.82** |
| Boost, per joblet | 1.16 | 1.14 | **1.34** | 1.61 | 1.52 | **1.46** |
| Steal from another domain | 14.59 | 15.28 | **14.57** | 17.26 | 16.25 | **16.67** |

On 4 threads, for all of them together:

| ns per operation | x64: g++ | clang++ | **Rust** | ARM64: g++ | clang++ | **Rust** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local adds and removals | 7.49 | 8.20 | **7.49** | 4.59 | 4.36 | **4.40** |
| One subtree for all the threads | 22.23 | 23.46 | **26.85** | 17.56 | 16.69 | **16.39** |
| Mixed priorities | 83.45 | 84.54 | **84.29** | 81.73 | 85.18 | **88.01** |
| Steals | 25.68 | 24.30 | **24.48** | 19.43 | 18.78 | **18.55** |
| Bursts of 512 | 6.35 | 5.81 | **5.98** | 4.17 | 4.19 | **4.11** |
| Fork and join | 22.04 | 22.20 | **21.19** | 15.63 | 15.90 | **15.11** |
| Task graph, stencil | 39.23 | 38.59 | **38.07** | 49.47 | 50.12 | **49.66** |
| Many producers, one consumer | 38.52 | 37.63 | **37.66** | 28.72 | 27.99 | **29.58** |

The same on Windows (Ryzen 9 5900X), the first rows on one thread and the last ones on 6:

| ns per operation | MSVC | clang-cl | **Rust** |
| --- | ---: | ---: | ---: |
| Add | 5.54 | 4.45 | **4.01** |
| Add a batch of 64, per joblet | 2.15 | 1.74 | **1.64** |
| Add, then remove | 10.66 | 8.80 | **8.57** |
| Remove, hit | 9.38 | 7.77 | **8.44** |
| Remove, miss | 2.75 | 3.12 | **2.68** |
| Remove with a mask, hit | 10.16 | 8.82 | **9.33** |
| Add to a full subtree, evicting | 24.06 | 23.11 | **20.87** |
| Add to a full subtree, spilling | 20.65 | 18.40 | **16.47** |
| Boost, per joblet | 1.09 | 1.16 | **1.16** |
| Steal from another domain | 14.45 | 13.90 | **12.43** |
| Local adds and removals | 1.77 | 1.57 | **1.45** |
| One subtree for all the threads | 12.72 | 12.85 | **13.20** |
| Mixed priorities | 59.79 | 53.29 | **53.34** |
| Steals | 13.73 | 13.88 | **14.25** |
| Bursts of 512 | 2.87 | 2.70 | **2.74** |
| Fork and join | 8.62 | 8.59 | **8.68** |
| Task graph, stencil | 12.30 | 12.46 | **11.92** |
| Many producers, one consumer | 16.20 | 14.88 | **15.26** |

How to read them:

* **Setup:** the three builds run in turns, row by row: 11 rounds on GitHub's runners, 9 on the Ryzen. C++ and Rust use the same instructions, x86-64-v3 or the ARM64 baseline.
* **Noise:** the rounds of a row differ by about 0.2% on one thread and 1% on 4 threads on Linux, by about 13% on the Ryzen, which was busy with other work, and by about 10% on macOS. Only the Linux numbers can tell a few percent apart. Another binary or another runner moves single rows by 10 to 20%, in both directions: `boost_n` on x64 went from 0.99 to 1.18 between two runs.
* **Older than a fix of the C++ benchmark:** its counter in *Fork and join* and *Task graph, stencil* was aligned but not padded, so the compiler could put other variables on the same line, which can slow C++ down (found by the author of joblet, [issue 1](https://github.com/bispribbit/joblet_rust/issues/1)). All the numbers but these two rows on Windows are from before the fix, and we did not measure Linux and macOS again: do not read a lead of Rust in these two rows there as one of the library. On Windows the two rows are new, from 60 rounds on the Ryzen while it was mostly idle. There the fix changes nothing beyond the noise, about 1%, because neither clang-cl nor MSVC had put anything on that line that the threads read all the time.
* **Where Rust is slower:** g++ compiles the masked misses better than LLVM does, for C++ as for Rust (`remove_miss_masked/one`: 1.1 ns against 2.3 on x64). Against clang++, two rows were slower in both of our runs on Linux: hits in a tree of one subtree on ARM64 (7 to 8%), and 4 threads that fight over one subtree on x64 (14 to 20%). The first is no slower on x64, nor the second on ARM64 and Windows, and we found no difference in the work that the two builds do.
* **Not measured:** more than 6 threads on Windows and more than 4 on Linux. The Ryzen had too few idle cores, and a thread that loses its core stops all the others there, in C++ as in Rust.

Reproduce it with a C++ compiler, CMake and Python, or start the workflow [Benchmark](.github/workflows/benchmark.yml):

```sh
git clone https://github.com/nfrechette/joblet ../joblet
git -C ../joblet checkout 6c8ee33ae0a0b4941da4db39301c1a30f1908852
cmake -S cpp_reference -B target/cpp_reference -DJOBLET_DIR=../joblet
cmake --build target/cpp_reference --config Release
cargo build --release -p joblet_bench
python scripts/compare.py "cpp=target/cpp_reference/joblet_cpp_bench" "rust=target/release/joblet_bench bench"
```

With Visual Studio, the C++ program is in `target/cpp_reference/Release`.

## Build and test

```sh
cargo test --release --workspace
cargo run --release -p joblet_bench -- bench
```

[docs/PORTING.md](docs/PORTING.md) lists the tests of joblet that have no equivalent here, and why.

## License

[MIT](LICENSE), the license of the original. This port is a machine translation of the C++ code, made with Claude, so the copyright of the original authors applies to it: keep their notices when you copy or distribute it. The license file of joblet is reproduced in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
