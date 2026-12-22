# How the port relates to the C++ library

The reference is [joblet](https://github.com/nfrechette/joblet) at commit `6c8ee33ae0a0b4941da4db39301c1a30f1908852` (v1.0.0). Its [implementation details](https://github.com/nfrechette/joblet/tree/6c8ee33ae0a0b4941da4db39301c1a30f1908852/docs/details) explain the protocols, and hold for this port: the masks, the memory orders, the layout of the nodes and the order in which a removal looks at the tree are the same. This page is about what differs, and about what to keep in mind when you change the code.

## Where things are

| C++ | Rust |
| --- | --- |
| `joblet.h`, `joblet_priority.h` | `joblet.rs`, `priority.rs` |
| `joblet_tree_settings.h` | `settings.rs`: the trait `TreeSettings`, and the macro `tree_settings!` |
| `joblet_thread_context.h`, `joblet_boost_context.h` | `thread_context.rs`, `boost_context.rs` |
| `joblet_tree.h`, `impl/joblet_tree.*.impl.h` | `tree/`: one file per subject (adds, removals, drains, masked and starved removals, spill lists, boosts, idle mask) |
| `joblet_dispatch.h` | the crate `joblet_dispatch` |
| `make`, `calculate_size` | `Tree::new_in`, `Tree::size_in` |
| `initialize` that returns false | a constructor that returns `None` |
| `JOBLET_ASSERT_CHECKS`, `JOBLET_EVICTION_STATS`, `JOBLET_CASCADE_STATS` | the features `assert_checks`, `eviction_stats`, `cascade_stats` |

## What the types rule out

The C++ library has states that a program must not use, checks for them, and tests of these checks. Here they do not exist:

- **An invalid tree.** The constructors return `None` for a bad number of subtrees or when the allocation fails. Settings that make no sense do not compile (see `src/rejected.rs`).
- **An unbound context, or one that outlives its tree.** A context borrows its tree from the start to the end, so there is no generation count and no second `initialize`.
- **A context shared by threads.** Operations take it by `&mut`.

A context of *another* tree of the same type is still possible. It panics by default, and `ContextValidation::unchecked()`, which is unsafe, removes the check. Where C++ returns 0 from `boost_n` for such a context, this port panics too.

The one thing left to the caller is the life of the joblets, so `add` and `add_batch` are unsafe and nothing else is.

## Tests

Every C++ test case is ported but these:

| C++ test | Why not |
| --- | --- |
| Adds and removals with no subtrees; contexts that refuse a tree with no subtrees | no such tree |
| Empty contexts, flush without a registration, registration with a second tree, contexts used after the tree is destroyed, generation mismatches at a reused address | no such context |
| Null joblets and null buffers | no such pointer |
| `assert_modes` (abort, throw, custom handlers) | an assert is a panic, and the program chooses what a panic does |

Other differences:

- A debug build runs fewer rounds of four stress tests, which take minutes otherwise. A release build runs as many as C++.
- The random sequences are not those of `std::mt19937`.
- C++ rebuilds its whole suite for each setting that it flips. Here a test is generic, and runs once per setting (`tests/common/mod.rs`).
- A context that was leaked while it holds free entries is not reported.
- `tests/genmc` is ported to [loom](https://github.com/tokio-rs/loom) in `tests/loom.rs`. Loom explores the models of spill lists, of deferred clears and of two parking workers up to 4 preemptions, and the others completely.
- The model of two parking workers has another setup. As in C++, its worker would hold both free entries of the leaf, the joblet would go to the other subtree, and no execution would reach the window that the final `contains` is there for. The test `idle_wake_two_workers_needs_contains` shows that this one does.
- `tests/small_tree.rs` is new: all the operations at once on trees of a few entries, for Miri and the sanitizers.

## What keeps it fast

A removal that hits takes about 6 ns, so one spilled register shows. What to check in the assembly (`cargo rustc --release -p joblet_bench -- --emit asm`) after a change:

- **The hot entry points have no stack frame.** They end on jumps to their cold paths. A call in such a function, whose result is not returned as it is, brings the frame back. That includes a call that the compiler knows the result of: this is why `invalid_context_trap` hides its return value.
- **Drains take their arguments in registers.** Windows passes four, so `DrainTarget` packs the subtree and the priority in one there.
- **`#[inline(always)]` and `#[inline(never)]` mirror the C++ annotations.** They are part of the design, not hints.
- **Locked instructions**: 1 per add into a leaf that already has work of its priority, 1 per removal that does not empty its leaf.

`crates/joblet_bench` has the same rows as `cpp_reference/bench.cpp`, and `scripts/compare.py` runs both in turns. What the threads write in a measured loop has a line of its own on both sides, `Padded` in Rust and `padded_t` in C++: `alignas` on a C++ variable does not keep others off the rest of its line, and a counter that shares it with the header of the jobs makes `bm_fork_join` 1.4 to 1.8 times as slow on a Ryzen 9 5900X. `joblet_bench trace` runs random operations and hashes every result and statistic: it must print the same as `joblet_cpp_trace`. CI checks that on x86-64 and ARM64, against g++ and clang++.

## `joblet_dispatch`

C++ compiles the tree twice, with different compiler flags, and picks one at load time. Cargo cannot compile a crate twice with different flags in one program. Here the settings of a tree say which instructions it may use (`TreeSettings::INSTRUCTION_SET`), and the macro `per_instruction_set!` compiles the out-of-line functions once per instruction set, with `#[target_feature]`. The tables, the contexts and the choice of a build work as in C++, behind types that borrow the tree.

## Left out

- The benchmarks against oneTBB and Work Contracts, and the ones that read the performance counters of Apple and Android devices. They say nothing about Rust against C++.
- The rows of the C++ benchmarks that measure something else than the cost of the operations: latency percentiles, the wake of parked threads, fairness, and the other shapes and payloads of the task graphs. The operations that they are made of are in the rows that are there.
- `JOBLET_EXTERN_TEMPLATE` and the CMake packaging, which have no use here.
