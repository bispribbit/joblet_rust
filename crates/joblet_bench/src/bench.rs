// Rust translation of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Measurements that `cpp_reference/bench.cpp` repeats with the C++ library: the same workloads, loops, thread placement
//! and clock. Keep the two in step. The rows take their names and shapes from the benchmarks of the C++ library.
//!
//! Prints one `name nanoseconds-per-operation` line per row whose name contains the filter.

#![expect(
    unsafe_code,
    reason = "adds are unsafe: the joblets live in vectors that outlive the tree"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "a measured loop does what the C++ one does, and a panic ends the program"
)]
#![expect(
    clippy::print_stdout,
    reason = "the rows are the output of the program"
)]
#![expect(
    clippy::inline_always,
    reason = "the measured loops must hold the calls to the tree and nothing else"
)]

use core::hint::spin_loop;
use core::ptr::NonNull;
use core::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use core::sync::atomic::{AtomicBool, AtomicU32};
use core::time::Duration;
use std::io::Write;
use std::thread;
use std::time::Instant;

use joblet::{
    BoostContext, DefaultSettings, IdleWake, Joblet, MultiDomain, SingleSubtree, ThreadContext,
    Tree, TreeSettings, tree_settings,
};

/// The operations of a timed batch. A batch spreads the cost of the clock, and keeps the setup out of the measured
/// time. It is smaller than a subtree of 4096 entries, so that the rows of the common paths never get to those of a
/// full tree.
const BATCH_SIZE: usize = 2048;
/// The same for a full tree: smaller, because the setup fills the tree again for every batch.
const COLD_BATCH_SIZE: usize = 1024;
/// The pairs between two looks at the clock, which costs more than an operation of the tree.
const OPS_PER_DEADLINE_CHECK: u64 = 256;
/// The misses in a row that end a drain. They are part of the measured time, so there are few of them, but enough to
/// get over a race that another thread won.
const MAX_DRAIN_ATTEMPTS: u32 = 64;
/// The priority of the rows that do not look at priorities: 0 is realtime, 1 high, 2 normal and 3 low.
const NORMAL: u32 = 2;
/// The entries of a subtree.
const SUBTREE_CAPACITY: usize = 4096;

type Handle = NonNull<Joblet>;

// The other two topologies: a single subtree without root masks, and domains between the subtrees and the root.
tree_settings! {
    struct Single {
        type Topology = SingleSubtree;
    }
}
tree_settings! {
    struct Multi {
        type Topology = MultiDomain;
    }
}
tree_settings! {
    struct Idle {
        type IdleWake = IdleWake;
    }
}
tree_settings! {
    struct Starved {
        const STARVED_REMOVAL_PERIOD: u32 = 16;
    }
}

/// Settings with the plain handle, which is what every row uses.
trait BenchSettings: TreeSettings<Handle = Handle> {}

impl<S: TreeSettings<Handle = Handle>> BenchSettings for S {}

type BenchTree<S> = Tree<4, S>;
type Context<'tree, S> = ThreadContext<'tree, 4, S>;

/// Uses a value without a store, which `black_box` would add to the measured loop.
#[inline(always)]
fn keep(value: bool) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    // SAFETY: the assembly is empty.
    unsafe {
        core::arch::asm!("/* {0} */", in(reg) usize::from(value), options(nomem, nostack));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    core::hint::black_box(value);
}

/// The number of processors of the machine.
///
/// It is read once, before the first thread is pinned: on Linux the count is that of the processors that the calling
/// thread may use, and a thread starts with the affinity of the one that spawned it.
fn num_processors() -> u32 {
    static NUM_PROCESSORS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

    *NUM_PROCESSORS
        .get_or_init(|| thread::available_parallelism().map_or(1, |count| count.get() as u32))
}

/// One thread per physical core first, then their SMT siblings, for processors that number siblings in pairs.
fn pin_thread(thread_index: u32) {
    let num_processors = num_processors();
    let num_cores = (num_processors / 2).max(1);
    let slot = thread_index % num_processors;
    let processor = if slot < num_cores {
        slot * 2 % num_processors
    } else {
        (slot - num_cores) * 2 + 1
    };

    core_affinity::set_for_current(core_affinity::CoreId {
        id: processor as usize,
    });
}

#[repr(align(128))]
struct Padded<T>(T);

/// Lets several threads start and end a measured window together.
///
/// It spins with a hint to the processor, because a thread that sleeps or yields takes long to come back.
struct SpinBarrier {
    num_threads: u32,
    num_waiting: Padded<AtomicU32>,
    round: Padded<AtomicU32>,
}

impl SpinBarrier {
    const fn new(num_threads: u32) -> Self {
        Self {
            num_threads,
            num_waiting: Padded(AtomicU32::new(0)),
            round: Padded(AtomicU32::new(0)),
        }
    }

    fn wait(&self) {
        let round_before = self.round.0.load(Acquire);

        if self.num_waiting.0.fetch_add(1, AcqRel) + 1 == self.num_threads {
            self.num_waiting.0.store(0, Relaxed);
            self.round.0.store(round_before + 1, Release);
            return;
        }

        while self.round.0.load(Acquire) == round_before {
            spin_loop();
        }
    }
}

/// A job of one line, so that a pool causes no false sharing: jobs move between cores in the rows with several threads.
#[repr(C, align(128))]
struct Job {
    joblet: Joblet,
    index: u32,
    num_pending: AtomicU32,
}

/// A job without padding for the rows with one thread, whose pools get much smaller this way, and for the steal of a
/// batch, where the producer is done before the other thread starts.
#[repr(C)]
struct SmallJob {
    joblet: Joblet,
    data: usize,
}

/// A job that starts with its joblet.
trait BenchJob: Sync {
    fn new(index: u32) -> Self;

    #[inline(always)]
    fn handle(&self) -> Handle
    where
        Self: Sized,
    {
        NonNull::from(self).cast()
    }
}

impl BenchJob for Job {
    fn new(index: u32) -> Self {
        Self {
            joblet: Joblet::new(),
            index,
            num_pending: AtomicU32::new(0),
        }
    }
}

impl BenchJob for SmallJob {
    fn new(_index: u32) -> Self {
        Self {
            joblet: Joblet::new(),
            data: 0,
        }
    }
}

impl Job {
    /// # Safety
    ///
    /// The joblet is part of a `Job`, and the job is alive for `'pool`.
    #[inline(always)]
    const unsafe fn from_handle<'pool>(handle: Handle) -> &'pool Self {
        // SAFETY: the joblet is the first field of a `repr(C)` job, and handles come from a reference to the job.
        unsafe { handle.cast::<Self>().as_ref() }
    }
}

fn new_jobs<J: BenchJob>(num_jobs: usize) -> Vec<J> {
    (0..num_jobs as u32).map(J::new).collect()
}

/// Adds one job of a pool that outlives the tree.
#[inline(always)]
fn add_job<S: BenchSettings, J: BenchJob>(
    tree: &BenchTree<S>,
    context: &mut Context<'_, S>,
    job: &J,
    priority: u32,
) {
    // SAFETY: every row declares its jobs before its tree, or drains the tree before they go, and adds a job only when
    // the tree does not hold it.
    let _idle_mask = unsafe { tree.add(context, job.handle(), priority) };
}

struct Total {
    min_seconds: f64,
    seconds: f64,
    num_ops: u64,
}

impl Total {
    const fn new(min_seconds: f64) -> Self {
        Self {
            min_seconds,
            seconds: 0.0,
            num_ops: 0,
        }
    }

    fn is_done(&self) -> bool {
        self.seconds >= self.min_seconds
    }

    fn add(&mut self, time: Duration, num_ops: u64) {
        self.seconds += time.as_secs_f64();
        self.num_ops += num_ops;
    }

    fn ns_per_op(&self) -> f64 {
        self.seconds * 1.0e9 / self.num_ops as f64
    }
}

/// Runs a closure on pinned threads, and returns what the first one returned.
fn parallel<T: Send>(num_threads: u32, run: impl Fn(u32) -> T + Sync) -> Option<T> {
    thread::scope(|scope| {
        let threads: Vec<_> = (0..num_threads)
            .map(|thread_index| {
                let run = &run;
                scope.spawn(move || {
                    pin_thread(thread_index);
                    run(thread_index)
                })
            })
            .collect();

        let mut results = threads
            .into_iter()
            .map(|thread| thread.join().ok())
            .collect::<Vec<_>>();
        results.swap_remove(0)
    })
}

fn new_tree<S: BenchSettings>(num_subtrees: u32) -> anyhow::Result<BenchTree<S>> {
    Tree::new(num_subtrees).ok_or_else(|| anyhow::anyhow!("no tree of {num_subtrees} subtrees"))
}

// One thread

#[inline(never)]
fn add_all<S: BenchSettings>(
    tree: &BenchTree<S>,
    context: &mut Context<'_, S>,
    jobs: &[SmallJob],
    priority: u32,
) {
    for job in jobs {
        add_job(tree, context, job, priority);
    }
}

#[inline(never)]
fn remove_all<S: BenchSettings>(tree: &BenchTree<S>, context: &mut Context<'_, S>) -> u64 {
    let mut count = 0;
    while tree.try_remove(context).is_some() {
        count += 1;
    }
    count
}

#[inline(never)]
fn remove_all_masked<S: BenchSettings>(
    tree: &BenchTree<S>,
    context: &mut Context<'_, S>,
    priority_mask: u32,
) -> u64 {
    let mut count = 0;
    while tree
        .try_remove_masked(context, priority_mask, u64::MAX)
        .is_some()
    {
        count += 1;
    }
    count
}

/// Time per add into the subtree of the context, without other threads.
///
/// Every priority does the same writes, so the four rows of `bm_add` should show the same time.
fn bench_add<S: BenchSettings>(min_seconds: f64, priority: u32) -> anyhow::Result<f64> {
    let jobs = new_jobs::<SmallJob>(BATCH_SIZE);
    let tree = new_tree::<S>(1)?;
    let mut context = ThreadContext::with_subtree(&tree, 0);
    let mut total = Total::new(min_seconds);

    while !total.is_done() {
        let start = Instant::now();
        add_all(&tree, &mut context, &jobs, priority);
        total.add(start.elapsed(), BATCH_SIZE as u64);
        remove_all(&tree, &mut context);
    }

    Ok(total.ns_per_op())
}

#[inline(never)]
fn add_runs(
    tree: &BenchTree<DefaultSettings>,
    context: &mut Context<'_, DefaultSettings>,
    joblets: &[Handle],
    run_length: usize,
) {
    for run in joblets.chunks_exact(run_length) {
        // SAFETY: as in `add_job`.
        unsafe { tree.add_batch(context, run, NORMAL) };
    }
}

/// Time per joblet of adds in runs, to compare with `bm_add`.
///
/// A run of 1 is the control: what it takes more than `bm_add` is the price of the interface. A leaf holds 64 entries,
/// so a longer run is split, which is part of the measurement. The pointers are collected before the clock starts, but
/// reading them is part of the cost.
fn bench_add_batch(min_seconds: f64, run_length: usize) -> anyhow::Result<f64> {
    let jobs = new_jobs::<SmallJob>(BATCH_SIZE);
    let joblets: Vec<Handle> = jobs.iter().map(BenchJob::handle).collect();
    let tree = new_tree(1)?;
    let mut context = ThreadContext::with_subtree(&tree, 0);
    let mut total = Total::new(min_seconds);

    while !total.is_done() {
        let start = Instant::now();
        add_runs(&tree, &mut context, &joblets, run_length);
        total.add(start.elapsed(), BATCH_SIZE as u64);
        remove_all(&tree, &mut context);
    }

    Ok(total.ns_per_op())
}

#[inline(never)]
fn run_pairs<S: BenchSettings>(tree: &BenchTree<S>, context: &mut Context<'_, S>) {
    for _ in 0..BATCH_SIZE {
        // Adds back the joblet that it got, because that is not always the one that it added last.
        let Some(joblet) = tree.try_remove(context) else {
            std::process::abort()
        };
        // SAFETY: as in `add_job`: the tree just returned the joblet.
        let _idle_mask = unsafe { tree.add(context, joblet, NORMAL) };
    }
}

/// Time per pair of a removal and an add, as of a task that schedules itself again.
///
/// `num_resident` is the number of other joblets in the same leaf of 64 entries. With 0, every removal empties the
/// leaf. With 63, the leaf never empties, so the pair is a reservation and a publish and little else.
fn bench_pair<S: BenchSettings>(min_seconds: f64, num_resident: usize) -> anyhow::Result<f64> {
    let jobs = new_jobs::<SmallJob>(num_resident + 1);
    let tree = new_tree::<S>(1)?;
    let mut context = ThreadContext::with_subtree(&tree, 0);
    let mut total = Total::new(min_seconds);
    // A new subtree hands out its entries in order, so all the joblets are in one leaf.
    add_all(&tree, &mut context, &jobs, NORMAL);

    while !total.is_done() {
        let start = Instant::now();
        run_pairs(&tree, &mut context);
        total.add(start.elapsed(), BATCH_SIZE as u64);
    }

    remove_all(&tree, &mut context);
    Ok(total.ns_per_op())
}

/// Time per removal from the subtree of the context, which is filled off the clock.
///
/// A removal looks at one priority after the other: realtime is the first test, low the last one. With a
/// `priority_mask`, this measures the masked removal, which has a walk of its own: with all the priorities, or with the
/// only one that has work.
fn bench_remove_hit<S: BenchSettings>(
    min_seconds: f64,
    priority: u32,
    priority_mask: Option<u32>,
) -> anyhow::Result<f64> {
    let jobs = new_jobs::<SmallJob>(BATCH_SIZE);
    let tree = new_tree::<S>(1)?;
    let mut context = ThreadContext::with_subtree(&tree, 0);
    let mut total = Total::new(min_seconds);

    while !total.is_done() {
        add_all(&tree, &mut context, &jobs, priority);
        let start = Instant::now();
        let count = match priority_mask {
            None => remove_all(&tree, &mut context),
            Some(priority_mask) => remove_all_masked(&tree, &mut context, priority_mask),
        };
        // The miss that ends the loop is in the measured time. One miss in a batch of hits does not show.
        total.add(start.elapsed(), count);
    }

    Ok(total.ns_per_op())
}

#[inline(never)]
fn miss<S: BenchSettings>(tree: &BenchTree<S>, context: &mut Context<'_, S>) {
    for _ in 0..BATCH_SIZE {
        keep(tree.try_remove(context).is_some());
    }
}

/// Time per removal from an empty tree, which is what a worker does that polls for work.
///
/// It looks at the subtree, at the root and for spilled joblets, and reserves nothing. A tree of a single subtree has
/// no root to look at.
fn bench_remove_miss<S: BenchSettings>(min_seconds: f64) -> anyhow::Result<f64> {
    let tree = new_tree::<S>(1)?;
    let mut context = ThreadContext::with_subtree(&tree, 0);
    let mut total = Total::new(min_seconds);

    while !total.is_done() {
        let start = Instant::now();
        miss(&tree, &mut context);
        total.add(start.elapsed(), BATCH_SIZE as u64);
    }

    Ok(total.ns_per_op())
}

/// The masks are arguments of a function that is not inlined, to hide their values from the optimizer.
#[inline(never)]
fn miss_masked(
    tree: &BenchTree<DefaultSettings>,
    context: &mut Context<'_, DefaultSettings>,
    priority_mask: u32,
    steal_mask: u64,
) {
    for _ in 0..BATCH_SIZE {
        keep(
            tree.try_remove_masked(context, priority_mask, steal_mask)
                .is_some(),
        );
    }
}

/// Time per masked removal that finds nothing, with all the priorities in the mask or with one.
///
/// With `is_held`, the only work is outside the steal mask. This is what a worker pays that waits before it steals from
/// farther away.
fn bench_remove_miss_masked(
    min_seconds: f64,
    priority_mask: u32,
    is_held: bool,
) -> anyhow::Result<f64> {
    let outside_job = new_jobs::<SmallJob>(1);
    let tree = new_tree(2)?;
    let mut context = ThreadContext::with_subtree(&tree, 0);
    let mut outside_context = ThreadContext::with_subtree(&tree, 1);
    let mut total = Total::new(min_seconds);

    if is_held {
        add_all(&tree, &mut outside_context, &outside_job, 3);
    }

    while !total.is_done() {
        let start = Instant::now();
        miss_masked(
            &tree,
            &mut context,
            priority_mask,
            if is_held { 0 } else { u64::MAX },
        );
        total.add(start.elapsed(), BATCH_SIZE as u64);
    }

    remove_all(&tree, &mut outside_context);
    Ok(total.ns_per_op())
}

/// Fills the subtree of the context, and times the adds that find it full.
///
/// Compare the rows with `bm_add` to see what a full tree costs:
///
/// * `bm_add_borrow`: a second subtree has free entries, and every add borrows one.
/// * `bm_add_evict`: the residents are less important, and every add spills one of them and takes its entry.
/// * `bm_add_spill`: the residents are more important. Every add looks in vain for a joblet of low priority to evict,
///   and is spilled itself. An add at low priority would skip that search.
fn bench_add_full(
    min_seconds: f64,
    num_subtrees: u32,
    resident_priority: u32,
    added_priority: u32,
) -> anyhow::Result<f64> {
    let jobs = new_jobs::<SmallJob>(SUBTREE_CAPACITY + COLD_BATCH_SIZE);
    let (residents, added) = jobs.split_at(SUBTREE_CAPACITY);
    let tree = new_tree::<DefaultSettings>(num_subtrees)?;
    let mut context = ThreadContext::with_subtree(&tree, 0);
    let mut total = Total::new(min_seconds);

    while !total.is_done() {
        add_all(&tree, &mut context, residents, resident_priority);
        let start = Instant::now();
        add_all(&tree, &mut context, added, added_priority);
        total.add(start.elapsed(), COLD_BATCH_SIZE as u64);
        remove_all(&tree, &mut context);
    }

    Ok(total.ns_per_op())
}

#[inline(never)]
fn remove_some(
    tree: &BenchTree<DefaultSettings>,
    context: &mut Context<'_, DefaultSettings>,
    num_attempts: usize,
) -> u64 {
    let mut count = 0;
    for _ in 0..num_attempts {
        count += u64::from(tree.try_remove(context).is_some());
    }
    count
}

/// Time per removal while joblets wait on a spill list: every one hands its entry to a spilled joblet, and publishes
/// that. Compare with `bm_remove_hit`.
fn bench_remove_drains_spill(min_seconds: f64) -> anyhow::Result<f64> {
    let jobs = new_jobs::<SmallJob>(SUBTREE_CAPACITY + COLD_BATCH_SIZE);
    let (residents, spilled) = jobs.split_at(SUBTREE_CAPACITY);
    let tree = new_tree(1)?;
    let mut context = ThreadContext::with_subtree(&tree, 0);
    let mut total = Total::new(min_seconds);

    while !total.is_done() {
        add_all(&tree, &mut context, residents, 0);
        add_all(&tree, &mut context, spilled, NORMAL);
        let start = Instant::now();
        let count = remove_some(&tree, &mut context, COLD_BATCH_SIZE);
        total.add(start.elapsed(), count);
        remove_all(&tree, &mut context);
    }

    Ok(total.ns_per_op())
}

/// Raises 64 waiting joblets per call, in a tree with one more important joblet. Time per raised joblet.
fn bench_boost(min_seconds: f64) -> anyhow::Result<f64> {
    let jobs = new_jobs::<SmallJob>(BATCH_SIZE + 1);
    let (waiting, important) = jobs.split_at(BATCH_SIZE);
    let tree = new_tree::<DefaultSettings>(1)?;
    let mut context = ThreadContext::with_subtree(&tree, 0);
    let mut boost_context = BoostContext::new(&tree);
    let mut total = Total::new(min_seconds);

    while !total.is_done() {
        // This one keeps the others waiting. A boost does nothing for work that has nothing more important before it.
        add_all(&tree, &mut context, important, 0);
        add_all(&tree, &mut context, waiting, 3);
        let mut num_boosted = 0;
        let start = Instant::now();
        for _ in 0..32 {
            num_boosted += u64::from(tree.boost_n(&mut boost_context, 64));
        }
        total.add(start.elapsed(), num_boosted);
        remove_all(&tree, &mut context);
    }

    Ok(total.ns_per_op())
}

// Several threads

/// One thread adds a batch, another one steals it all: the cost of a steal from a warm line of another core.
///
/// The subtree of the thief is empty, so every call goes on to the root and pulls the lines of the leaf over. The rows
/// differ in the masks on the way: those of the root alone, of the root and one domain, or of the root and a domain per
/// thread, where a drain clears two levels.
fn bench_steal<S: BenchSettings>(
    min_seconds: f64,
    tree: Option<BenchTree<S>>,
) -> anyhow::Result<f64> {
    let jobs = new_jobs::<SmallJob>(BATCH_SIZE);
    let tree = tree.ok_or_else(|| anyhow::anyhow!("no tree"))?;
    let barrier = SpinBarrier::new(2);
    let is_done = AtomicBool::new(false);
    let ns_per_op = shared_result();

    parallel(2, |thread_index| {
        let mut context = ThreadContext::with_subtree(&tree, thread_index);
        let mut total = Total::new(min_seconds);
        loop {
            if thread_index == 0 {
                add_all(&tree, &mut context, &jobs, NORMAL);
            }
            barrier.wait();
            if thread_index == 1 {
                let start = Instant::now();
                let count = remove_all(&tree, &mut context);
                total.add(start.elapsed(), count);
                is_done.store(total.is_done(), Relaxed);
            }
            barrier.wait();
            if is_done.load(Relaxed) {
                break;
            }
        }
        if thread_index == 1 {
            ns_per_op.store(total.ns_per_op().to_bits(), Relaxed);
        }
    });

    Ok(f64::from_bits(ns_per_op.load(Relaxed)))
}

/// The place where a thread other than the first leaves its result, as the bits of an `f64`.
const fn shared_result() -> core::sync::atomic::AtomicU64 {
    core::sync::atomic::AtomicU64::new(0)
}

/// A xorshift generator, which stays in a register and costs little.
#[inline(always)]
const fn next_random(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// The priorities that an add draws from: all normal, a frame of a game with 1 realtime, 2 high, 8 normal and 5 low,
/// and a quarter of each, which is the worst case for the contention on the masks.
const MIXES: [[u32; 16]; 3] = [
    [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3],
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
];

/// Removes a joblet and adds it back until the deadline. Returns the number of pairs.
#[inline(never)]
fn run_window<S: BenchSettings, const IS_MIXED: bool>(
    tree: &BenchTree<S>,
    context: &mut Context<'_, S>,
    mix: &[u32; 16],
    mut random: u32,
    deadline: Instant,
) -> u64 {
    let mut num_ops = 0;
    loop {
        for _ in 0..OPS_PER_DEADLINE_CHECK {
            let joblet = loop {
                if let Some(joblet) = tree.try_remove(context) {
                    break joblet;
                }
            };
            // A new priority for every add. If the joblets kept theirs, only the most important ones would go around,
            // and the others would sit in the tree.
            let priority = if IS_MIXED {
                mix[(next_random(&mut random) % 16) as usize]
            } else {
                NORMAL
            };
            // SAFETY: as in `add_job`: the tree just returned the joblet.
            let _idle_mask = unsafe { tree.add(context, joblet, priority) };
        }
        num_ops += OPS_PER_DEADLINE_CHECK;
        if Instant::now() >= deadline {
            return num_ops;
        }
    }
}

/// Every thread removes a joblet and adds it back for a fixed time. Returns the time divided by the pairs of all the
/// threads: the inverse of the throughput.
///
/// The window has a fixed time and not a fixed number of pairs. Otherwise, the threads that finish first would spin at
/// the barrier and take the cores from the late ones.
///
/// With a subtree per thread, every thread finds its work at home. `num_resident` joblets per thread fill one leaf (64)
/// or a quarter of the subtree (1024), or leave a leaf that every removal empties (1). With one subtree for all
/// (`bm_scaling_aliased`), the threads walk the same masks and race for the same joblets.
///
/// With a mix, removals take the important work first, so the residents drift toward the lower priorities.
fn bench_scaling<S: BenchSettings, const IS_MIXED: bool>(
    min_seconds: f64,
    num_threads: u32,
    num_subtrees: u32,
    num_resident: usize,
    mix: usize,
) -> anyhow::Result<f64> {
    let jobs = new_jobs::<Job>(num_threads as usize * num_resident);
    let tree = new_tree::<S>(num_subtrees)?;
    let barrier = SpinBarrier::new(num_threads);
    let num_ops = core::sync::atomic::AtomicU64::new(0);
    let mix = &MIXES[mix];

    let seconds = parallel(num_threads, |thread_index| {
        let mut context = ThreadContext::with_subtree(&tree, thread_index);
        let mut random = thread_index + 1;
        let first_job = thread_index as usize * num_resident;
        for job in &jobs[first_job..first_job + num_resident] {
            let priority = if IS_MIXED {
                mix[(next_random(&mut random) % 16) as usize]
            } else {
                NORMAL
            };
            add_job(&tree, &mut context, job, priority);
        }
        barrier.wait();
        let start = Instant::now();
        let deadline = start + Duration::from_secs_f64(min_seconds);
        let count = run_window::<S, IS_MIXED>(&tree, &mut context, mix, random, deadline);
        barrier.wait();
        let seconds = start.elapsed().as_secs_f64();
        num_ops.fetch_add(count, Relaxed);
        barrier.wait();
        while tree.try_remove(&mut context).is_some() {}
        seconds
    });

    let mut context = ThreadContext::with_subtree(&tree, 0);
    while tree.try_remove(&mut context).is_some() {}
    Ok(seconds.unwrap_or(f64::NAN) * 1.0e9 / num_ops.load(Relaxed) as f64)
}

/// Removes joblets until the tree stays empty for a number of attempts.
///
/// One miss is not enough: a removal can lose a race while there is work left.
#[inline(always)]
fn drain_shared<S: BenchSettings>(tree: &BenchTree<S>, context: &mut Context<'_, S>) {
    let mut attempt = 0;
    while attempt < MAX_DRAIN_ATTEMPTS {
        if tree.try_remove(context).is_some() {
            attempt = 0;
        }
        attempt += 1;
    }
}

/// One thread or all of them add `burst` joblets each, and then the consumers drain the tree together.
///
/// With one producer (`bm_scaling_steal`), the subtrees of the consumers are empty, so every removal goes through the
/// root and contends for the leaves of the producer. Its batch fits in one subtree, so no add has to borrow.
///
/// With a burst per thread (`bm_scaling_burst`), this is the time to get the tree empty, as with the bursts of a real
/// program. A removal sees in the masks of the root that nothing is left, whatever the size of the burst was.
///
/// Only the drain is measured. The barrier makes sure that everything is in the tree before it starts.
fn bench_drain(
    min_seconds: f64,
    num_threads: u32,
    num_producers: u32,
    burst: usize,
) -> anyhow::Result<f64> {
    let jobs = new_jobs::<Job>(num_producers as usize * burst);
    let tree = new_tree::<DefaultSettings>(num_threads)?;
    let barrier = SpinBarrier::new(num_threads);
    let is_done = AtomicBool::new(false);

    let ns_per_op = parallel(num_threads, |thread_index| {
        let mut context = ThreadContext::with_subtree(&tree, thread_index);
        let mut total = Total::new(min_seconds);
        let is_consumer = num_producers == num_threads || thread_index != 0;
        loop {
            if thread_index < num_producers {
                let first_job = thread_index as usize * burst;
                for job in &jobs[first_job..first_job + burst] {
                    add_job(&tree, &mut context, job, NORMAL);
                }
            }
            barrier.wait();
            let start = Instant::now();
            if is_consumer {
                drain_shared(&tree, &mut context);
            }
            barrier.wait();
            if thread_index == 0 {
                total.add(start.elapsed(), jobs.len() as u64);
                is_done.store(total.is_done(), Relaxed);
            }
            while tree.try_remove(&mut context).is_some() {}
            barrier.wait();
            if is_done.load(Relaxed) {
                break;
            }
        }
        total.ns_per_op()
    });

    Ok(ns_per_op.unwrap_or(f64::NAN))
}

/// Every thread fills its own subtree, and then adds more important joblets at the same time as the others.
fn bench_evict_contended(min_seconds: f64, num_threads: u32) -> anyhow::Result<f64> {
    let num_per_thread = SUBTREE_CAPACITY + BATCH_SIZE;
    let jobs = new_jobs::<Job>(num_threads as usize * num_per_thread);
    let tree = new_tree::<DefaultSettings>(num_threads)?;
    let barrier = SpinBarrier::new(num_threads);
    let is_done = AtomicBool::new(false);

    let ns_per_op = parallel(num_threads, |thread_index| {
        let mut context = ThreadContext::with_subtree(&tree, thread_index);
        let mut total = Total::new(min_seconds);
        let first_job = thread_index as usize * num_per_thread;
        let (residents, added) =
            jobs[first_job..first_job + num_per_thread].split_at(SUBTREE_CAPACITY);
        loop {
            // Hands the cached entries back, so that the subtrees have no free entry left once they are filled.
            context.flush();
            barrier.wait();
            for job in residents {
                add_job(&tree, &mut context, job, 3);
            }
            barrier.wait();
            let start = Instant::now();
            // Every subtree is full since the last barrier. Without it, an add could borrow an entry from a slower
            // thread.
            for job in added {
                add_job(&tree, &mut context, job, 1);
            }
            barrier.wait();
            if thread_index == 0 {
                total.add(start.elapsed(), u64::from(num_threads) * BATCH_SIZE as u64);
                is_done.store(total.is_done(), Relaxed);
            }
            barrier.wait();
            drain_shared(&tree, &mut context);
            barrier.wait();
            while tree.try_remove(&mut context).is_some() {}
            barrier.wait();
            if is_done.load(Relaxed) {
                break;
            }
        }
        total.ns_per_op()
    });

    Ok(ns_per_op.unwrap_or(f64::NAN))
}

/// A binary tree of jobs: running one adds its two children. Time per job.
///
/// The threads share the tree of jobs, and get their part of it by stealing. Misses are normal while few jobs are
/// ready, so the end of a round is a count of the leaves and not a number of misses.
fn bench_fork_join(min_seconds: f64, num_threads: u32) -> anyhow::Result<f64> {
    const NUM_JOBS: u32 = (1 << 15) - 1;

    let jobs = new_jobs::<Job>(NUM_JOBS as usize);
    let tree = new_tree::<DefaultSettings>(num_threads)?;
    let barrier = SpinBarrier::new(num_threads);
    let num_leaves_left = Padded(AtomicU32::new(0));
    let is_done = Padded(AtomicBool::new(false));

    let ns_per_op = parallel(num_threads, |thread_index| {
        let mut context = ThreadContext::with_subtree(&tree, thread_index);
        let mut total = Total::new(min_seconds);
        loop {
            if thread_index == 0 {
                num_leaves_left.0.store(NUM_JOBS / 2 + 1, Relaxed);
            }
            barrier.wait();
            let start = Instant::now();
            if thread_index == 0 {
                // In the measured time, because it is part of the traversal.
                add_job(&tree, &mut context, &jobs[0], NORMAL);
            }
            while num_leaves_left.0.load(Acquire) != 0 {
                while let Some(joblet) = tree.try_remove(&mut context) {
                    // SAFETY: the tree holds jobs of `jobs` alone.
                    let index = unsafe { Job::from_handle(joblet) }.index as usize;
                    if index < NUM_JOBS as usize / 2 {
                        add_job(&tree, &mut context, &jobs[2 * index + 1], NORMAL);
                        add_job(&tree, &mut context, &jobs[2 * index + 2], NORMAL);
                    } else {
                        num_leaves_left.0.fetch_sub(1, AcqRel);
                    }
                }
            }
            barrier.wait();
            if thread_index == 0 {
                total.add(start.elapsed(), u64::from(NUM_JOBS));
                is_done.0.store(total.is_done(), Relaxed);
            }
            barrier.wait();
            if is_done.0.load(Relaxed) {
                break;
            }
        }
        total.ns_per_op()
    });

    Ok(ns_per_op.unwrap_or(f64::NAN))
}

const STENCIL_WIDTH: usize = 64;

/// Tells the three neighbors of a column in the next step that it ran, and adds those that waited for it alone.
#[inline(always)]
fn add_ready_jobs(
    tree: &BenchTree<DefaultSettings>,
    context: &mut Context<'_, DefaultSettings>,
    next_jobs: &[Job],
    column: usize,
) {
    for offset in 0..3 {
        let next = &next_jobs[(column + STENCIL_WIDTH - 1 + offset) % STENCIL_WIDTH];
        // Release publishes what this job wrote. Acquire shows the last of the three what the others wrote, before it
        // adds the next job.
        if next.num_pending.fetch_sub(1, AcqRel) == 1 {
            add_job(tree, context, next, NORMAL);
        }
    }
}

/// A stencil of 64 jobs a step: a job runs once its three neighbors of the step before did. Time per job.
///
/// A job adds the ones that it makes ready, so the number of joblets in the tree goes up and down. Misses are normal
/// between two steps. Adding the first step is in the measured time, which is less than 1% of the jobs.
fn bench_task_graph_stencil(min_seconds: f64, num_threads: u32) -> anyhow::Result<f64> {
    const NUM_JOBS: usize = STENCIL_WIDTH * 256;

    let jobs = new_jobs::<Job>(NUM_JOBS);
    let tree = new_tree::<DefaultSettings>(num_threads)?;
    let barrier = SpinBarrier::new(num_threads);
    let num_last_left = Padded(AtomicU32::new(0));
    let is_done = Padded(AtomicBool::new(false));

    let ns_per_op = parallel(num_threads, |thread_index| {
        let mut context = ThreadContext::with_subtree(&tree, thread_index);
        let mut total = Total::new(min_seconds);
        loop {
            if thread_index == 0 {
                for job in &jobs {
                    job.num_pending.store(3, Relaxed);
                }
                num_last_left.0.store(STENCIL_WIDTH as u32, Relaxed);
            }
            barrier.wait();
            let start = Instant::now();
            if thread_index == 0 {
                for job in &jobs[..STENCIL_WIDTH] {
                    add_job(&tree, &mut context, job, NORMAL);
                }
            }
            while num_last_left.0.load(Acquire) != 0 {
                while let Some(joblet) = tree.try_remove(&mut context) {
                    // SAFETY: the tree holds jobs of `jobs` alone.
                    let index = unsafe { Job::from_handle(joblet) }.index as usize;
                    let next_step = index - index % STENCIL_WIDTH + STENCIL_WIDTH;
                    if let Some(next_jobs) = jobs.get(next_step..next_step + STENCIL_WIDTH) {
                        add_ready_jobs(&tree, &mut context, next_jobs, index % STENCIL_WIDTH);
                    } else {
                        num_last_left.0.fetch_sub(1, AcqRel);
                    }
                }
            }
            barrier.wait();
            if thread_index == 0 {
                total.add(start.elapsed(), NUM_JOBS as u64);
                is_done.0.store(total.is_done(), Relaxed);
            }
            barrier.wait();
            if is_done.0.load(Relaxed) {
                break;
            }
        }
        total.ns_per_op()
    });

    Ok(ns_per_op.unwrap_or(f64::NAN))
}

/// Producers add while one consumer removes. Time per joblet.
///
/// The consumer has a subtree of its own that stays empty, so it steals every joblet, while the producers add to
/// theirs. In a tree of a single subtree, all the threads share that one, and there is no root level.
fn bench_mpsc<S: BenchSettings>(min_seconds: f64, num_producers: u32) -> anyhow::Result<f64> {
    const NUM_PER_PRODUCER: usize = 1024;

    let jobs = new_jobs::<Job>(num_producers as usize * NUM_PER_PRODUCER);
    let tree = new_tree::<S>(num_producers + 1)?;
    let barrier = SpinBarrier::new(num_producers + 1);
    let is_done = AtomicBool::new(false);

    let ns_per_op = parallel(num_producers + 1, |thread_index| {
        let mut context = ThreadContext::with_subtree(&tree, thread_index);
        let mut total = Total::new(min_seconds);
        loop {
            barrier.wait();
            if thread_index == 0 {
                let start = Instant::now();
                let mut count = 0;
                while count < jobs.len() {
                    count += usize::from(tree.try_remove(&mut context).is_some());
                }
                total.add(start.elapsed(), count as u64);
                is_done.store(total.is_done(), Relaxed);
            } else {
                let first_job = (thread_index as usize - 1) * NUM_PER_PRODUCER;
                for job in &jobs[first_job..first_job + NUM_PER_PRODUCER] {
                    add_job(&tree, &mut context, job, NORMAL);
                }
            }
            barrier.wait();
            if is_done.load(Relaxed) {
                break;
            }
        }
        total.ns_per_op()
    });

    Ok(ns_per_op.unwrap_or(f64::NAN))
}

/// Which rows to run, and for how long.
pub struct Options<'arguments> {
    /// A part of the name of the rows, or `=` and a whole name.
    pub filter: &'arguments str,
    /// The measured time per row.
    pub min_seconds: f64,
}

impl Options<'_> {
    /// Runs one row on a pinned thread of its own.
    fn row(
        &self,
        name: &str,
        run: impl Fn(f64) -> anyhow::Result<f64> + Sync,
    ) -> anyhow::Result<()> {
        let is_selected = self
            .filter
            .strip_prefix('=')
            .map_or_else(|| name.contains(self.filter), |exact| name == exact);
        if !is_selected {
            return Ok(());
        }

        let result = parallel(1, |_| run(self.min_seconds))
            .ok_or_else(|| anyhow::anyhow!("{name} panicked"))??;
        println!("{name} {result:.4}");
        std::io::stdout().flush()?;
        Ok(())
    }
}

/// Runs the rows that the options select.
pub fn run(options: &Options<'_>) -> anyhow::Result<()> {
    type Default = DefaultSettings;

    for priority in 0..4 {
        options.row(&format!("bm_add/priority:{priority}"), |time| {
            bench_add::<Default>(time, priority)
        })?;
    }
    options.row("bm_topology_add/single_subtree", |time| {
        bench_add::<Single>(time, NORMAL)
    })?;
    options.row("bm_topology_add/multi_domain", |time| {
        bench_add::<Multi>(time, NORMAL)
    })?;
    // Every length divides the batch size, so that each row adds as many joblets.
    for run_length in [1, 8, 64, 256] {
        options.row(&format!("bm_add_batch/run:{run_length}"), |time| {
            bench_add_batch(time, run_length)
        })?;
    }
    for resident in [0, 63] {
        let suffix = format!("resident:{resident}");
        options.row(&format!("bm_add_remove_pair/{suffix}"), |time| {
            bench_pair::<Default>(time, resident)
        })?;
        options.row(
            &format!("bm_topology_pair/single_subtree/{suffix}"),
            |time| bench_pair::<Single>(time, resident),
        )?;
        options.row(&format!("bm_topology_pair/multi_domain/{suffix}"), |time| {
            bench_pair::<Multi>(time, resident)
        })?;
        options.row(&format!("bm_idle_wake_pair/{suffix}"), |time| {
            bench_pair::<Idle>(time, resident)
        })?;
        options.row(&format!("bm_starved_pair/{suffix}"), |time| {
            bench_pair::<Starved>(time, resident)
        })?;
    }
    for priority in 0..4 {
        options.row(&format!("bm_remove_hit/priority:{priority}"), |time| {
            bench_remove_hit::<Default>(time, priority, None)
        })?;
    }
    options.row("bm_topology_remove_hit/single_subtree", |time| {
        bench_remove_hit::<Single>(time, NORMAL, None)
    })?;
    options.row("bm_topology_remove_hit/multi_domain", |time| {
        bench_remove_hit::<Multi>(time, NORMAL, None)
    })?;
    options.row("bm_remove_hit_masked/all", |time| {
        bench_remove_hit::<Default>(time, NORMAL, Some(15))
    })?;
    options.row("bm_remove_hit_masked/one", |time| {
        bench_remove_hit::<Default>(time, NORMAL, Some(1 << NORMAL))
    })?;
    options.row("bm_remove_miss", bench_remove_miss::<Default>)?;
    options.row(
        "bm_topology_remove_miss/single_subtree",
        bench_remove_miss::<Single>,
    )?;
    options.row(
        "bm_topology_remove_miss/multi_domain",
        bench_remove_miss::<Multi>,
    )?;
    options.row("bm_remove_miss_masked/all", |time| {
        bench_remove_miss_masked(time, 15, false)
    })?;
    options.row("bm_remove_miss_masked/one", |time| {
        bench_remove_miss_masked(time, 8, false)
    })?;
    options.row("bm_remove_miss_masked/held", |time| {
        bench_remove_miss_masked(time, 15, true)
    })?;
    options.row("bm_add_borrow", |time| {
        bench_add_full(time, 2, NORMAL, NORMAL)
    })?;
    options.row("bm_add_evict", |time| bench_add_full(time, 1, 3, 0))?;
    options.row("bm_add_spill", |time| bench_add_full(time, 1, 0, NORMAL))?;
    options.row("bm_remove_drains_spill", bench_remove_drains_spill)?;
    options.row("bm_boost_n", bench_boost)?;

    options.row("bm_domain_steal/single_domain", |time| {
        bench_steal::<Default>(time, Tree::new(2))
    })?;
    options.row("bm_domain_steal/multi_one_domain", |time| {
        bench_steal::<Multi>(time, Tree::with_domains(&[2]))
    })?;
    options.row("bm_domain_steal/multi_per_thread", |time| {
        bench_steal::<Multi>(time, Tree::with_domains(&[1, 1]))
    })?;

    let num_processors = num_processors().max(2);
    let mut thread_counts = vec![2, num_processors / 4, num_processors / 2, num_processors];
    thread_counts.retain(|&count| count >= 2);
    thread_counts.dedup();

    for threads in thread_counts {
        run_parallel_rows(options, threads)?;
    }

    Ok(())
}

fn run_parallel_rows(options: &Options<'_>, threads: u32) -> anyhow::Result<()> {
    type Default = DefaultSettings;

    let row = |name: &str, run: &(dyn Fn(f64) -> anyhow::Result<f64> + Sync)| {
        options.row(&format!("{name}/threads:{threads}"), run)
    };

    row("bm_scaling_local/joblets:64", &|time| {
        bench_scaling::<Default, false>(time, threads, threads, 64, 0)
    })?;
    row("bm_scaling_local/joblets:1024", &|time| {
        bench_scaling::<Default, false>(time, threads, threads, 1024, 0)
    })?;
    row("bm_scaling_local/joblets:1", &|time| {
        bench_scaling::<Default, false>(time, threads, threads, 1, 0)
    })?;
    row("bm_domain_scaling_local/joblets:64", &|time| {
        bench_scaling::<Multi, false>(time, threads, threads, 64, 0)
    })?;
    row("bm_scaling_aliased/subtrees:1/joblets:64", &|time| {
        bench_scaling::<Default, false>(time, threads, 1, 64, 0)
    })?;
    row("bm_priority_mix/mixed", &|time| {
        bench_scaling::<Default, true>(time, threads, threads, 64, 1)
    })?;
    row("bm_priority_mix/spread", &|time| {
        bench_scaling::<Default, true>(time, threads, threads, 64, 2)
    })?;
    row("bm_scaling_steal", &|time| {
        bench_drain(time, threads, 1, BATCH_SIZE)
    })?;
    row("bm_scaling_burst/burst:512", &|time| {
        bench_drain(time, threads, threads, 512)
    })?;
    row("bm_add_evict_contended", &|time| {
        bench_evict_contended(time, threads)
    })?;
    row("bm_fork_join", &|time| bench_fork_join(time, threads))?;
    row("bm_task_graph_stencil", &|time| {
        bench_task_graph_stencil(time, threads)
    })?;
    row("bm_mpsc/single_subtree", &|time| {
        bench_mpsc::<Single>(time, threads - 1)
    })?;
    row("bm_mpsc/single_domain", &|time| {
        bench_mpsc::<Default>(time, threads - 1)
    })
}
