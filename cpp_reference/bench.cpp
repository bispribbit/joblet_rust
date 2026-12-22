// Based on the benchmarks of joblet.
// Copyright (c) 2026 Nicholas Frechette & Joblet contributors
// SPDX-License-Identifier: MIT (see LICENSE)

// The C++ side of `joblet_bench bench`: the same workloads, loops, thread placement and clock. Keep it in step with
// crates/joblet_bench/src/bench.rs. The rows take their names and shapes from the benchmarks of the C++ library.
//
// Prints one `name nanoseconds-per-operation` line per row whose name contains the first argument.

#include <joblet/joblet_tree.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
	#define WIN32_LEAN_AND_MEAN
	#define NOMINMAX
	#include <windows.h>
#elif defined(__linux__)
	#include <sched.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
	#include <immintrin.h>
#endif

using namespace joblet;
using bench_clock_t = std::chrono::steady_clock;

// The operations of a timed batch. A batch spreads the cost of the clock, and keeps the setup out of the measured time.
// It is smaller than a subtree of 4096 entries, so that the rows of the common paths never get to those of a full tree.
static constexpr uint32_t k_batch_size = 2048;
// The same for a full tree: smaller, because the setup fills the tree again for every batch.
static constexpr uint32_t k_cold_batch_size = 1024;
// The pairs between two looks at the clock, which costs more than an operation of the tree.
static constexpr uint32_t k_ops_per_deadline_check = 256;
// The misses in a row that end a drain. They are part of the measured time, so there are few of them, but enough to get
// over a race that another thread won.
static constexpr uint32_t k_max_drain_attempts = 64;
// The priority of the rows that do not look at priorities: 0 is realtime, 1 high, 2 normal and 3 low.
static constexpr uint32_t k_normal = 2;

static double g_min_seconds = 0.05;
static const char* g_filter = "";
static bool g_is_exact = false;

#if defined(_MSC_VER) && !defined(__clang__)
	#define NOINLINE __declspec(noinline)
// Uses a value, so that the compiler does not drop the call that returned it. Without a store, where there is inline
// assembly.
template<class T>
static void keep(T value)
{
	static volatile uint64_t sink;
	sink = uint64_t(value);
}
#else
	#define NOINLINE __attribute__((noinline))
template<class T>
static void keep(T value)
{
	asm volatile("" : : "r"(value));
}
#endif

// Tells the processor that this thread spins, which leaves the core to its SMT sibling.
static void cpu_relax()
{
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#elif defined(__aarch64__)
	__asm__ __volatile__("yield");
#endif
}

// One thread per physical core first, then their SMT siblings, for processors that number siblings in pairs.
static void pin_thread(uint32_t thread_index)
{
	const uint32_t num_processors = std::max(std::thread::hardware_concurrency(), 1U);
	const uint32_t num_cores = std::max(num_processors / 2, 1U);
	const uint32_t slot = thread_index % num_processors;
	const uint32_t processor = slot < num_cores ? slot * 2 % num_processors : (slot - num_cores) * 2 + 1;
#if defined(_WIN32)
	SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << processor);
#elif defined(__linux__)
	cpu_set_t set;
	CPU_ZERO(&set);
	CPU_SET(processor, &set);
	sched_setaffinity(0, sizeof(set), &set);
#else
	(void)processor;
#endif
}

// A value alone on its line, like `Padded` in bench.rs. `alignas` on a variable only places its start: the compiler may
// still put other variables in the rest of the line, and every write would take them away from the other threads.
template<class value_t>
struct alignas(128) padded_t
{
	value_t value{};
};

// Lets several threads start and end a measured window together.
//
// It spins with a hint to the processor, because a thread that sleeps or yields takes long to come back.
struct spin_barrier_t
{
	explicit spin_barrier_t(uint32_t num_threads_) : num_threads(num_threads_) {}

	void wait()
	{
		const uint32_t round_before = round.value.load(std::memory_order_acquire);
		if (num_waiting.value.fetch_add(1, std::memory_order_acq_rel) + 1 == num_threads)
		{
			num_waiting.value.store(0, std::memory_order_relaxed);
			round.value.store(round_before + 1, std::memory_order_release);
			return;
		}
		while (round.value.load(std::memory_order_acquire) == round_before)
			cpu_relax();
	}

	uint32_t num_threads;
	padded_t<std::atomic<uint32_t>> num_waiting;
	padded_t<std::atomic<uint32_t>> round;
};

// A job of one line, so that a pool causes no false sharing: jobs move between cores in the rows with several threads.
struct alignas(128) job_t : joblet_t
{
	uint32_t index = 0;
	std::atomic<uint32_t> num_pending{ 0 };
};

// A job without padding for the rows with one thread, whose pools get much smaller this way, and for the steal of a
// batch, where the producer is done before the other thread starts.
struct small_job_t : joblet_t
{
	void* data = nullptr;
};

static double seconds_between(bench_clock_t::time_point start, bench_clock_t::time_point end)
{
	return std::chrono::duration<double>(end - start).count();
}

struct total_t
{
	double seconds = 0.0;
	uint64_t num_ops = 0;

	bool is_done() const { return seconds >= g_min_seconds; }
	void add(double seconds_, uint64_t num_ops_) { seconds += seconds_; num_ops += num_ops_; }
	double ns_per_op() const { return seconds * 1.0e9 / double(num_ops); }
};

static bool is_selected(const std::string& name)
{
	return g_is_exact ? name == g_filter : name.find(g_filter) != std::string::npos;
}

// Runs one row on a pinned thread of its own.
template<class fn_t>
static void row(const std::string& name, fn_t&& fn)
{
	if (!is_selected(name))
		return;
	double result = 0.0;
	std::thread thread([&]() { pin_thread(0); result = fn(); });
	thread.join();
	std::printf("%s %.4f\n", name.c_str(), result);
	std::fflush(stdout);
}

template<class fn_t>
static void parallel(uint32_t num_threads, fn_t&& fn)
{
	std::vector<std::thread> threads;
	for (uint32_t thread_index = 0; thread_index < num_threads; ++thread_index)
		threads.emplace_back([&, thread_index]() { pin_thread(thread_index); fn(thread_index); });
	for (std::thread& thread : threads)
		thread.join();
}

//////////////////////////////////////////////////////////////////////////
// Settings

// The other two topologies: a single subtree without root masks, and domains between the subtrees and the root.
struct single_t : joblet_tree_settings_t
{
	static constexpr joblet_tree_topology_t k_topology = joblet_tree_topology_t::single_subtree;
};
struct multi_t : joblet_tree_settings_t
{
	static constexpr joblet_tree_topology_t k_topology = joblet_tree_topology_t::multi_domain;
};
struct idle_t : joblet_tree_settings_t
{
	static constexpr bool k_idle_wake = true;
};
struct starved_t : joblet_tree_settings_t
{
	static constexpr uint32_t k_starved_removal_period = 16;
};

template<class settings_t>
using bench_tree_t = joblet_tree_t<4, settings_t>;
template<class settings_t>
using bench_context_t = typename bench_tree_t<settings_t>::thread_context_t;
using tree_t = bench_tree_t<joblet_tree_settings_t>;
using context_t = tree_t::thread_context_t;

//////////////////////////////////////////////////////////////////////////
// One thread

template<class settings_t>
static NOINLINE void add_all(bench_tree_t<settings_t>& tree, bench_context_t<settings_t>& context, small_job_t* jobs, uint32_t num_jobs, uint32_t priority)
{
	for (uint32_t index = 0; index < num_jobs; ++index)
		(void)tree.add(context, jobs[index], priority);
}

template<class settings_t>
static NOINLINE uint64_t remove_all(bench_tree_t<settings_t>& tree, bench_context_t<settings_t>& context)
{
	uint64_t count = 0;
	while (tree.try_remove(context) != nullptr)
		++count;
	return count;
}

template<class settings_t>
static NOINLINE uint64_t remove_all_masked(bench_tree_t<settings_t>& tree, bench_context_t<settings_t>& context, uint32_t priority_mask)
{
	uint64_t count = 0;
	while (tree.try_remove(context, priority_mask) != nullptr)
		++count;
	return count;
}

// Time per add into the subtree of the context, without other threads.
//
// Every priority does the same writes, so the four rows of `bm_add` should show the same time.
template<class settings_t>
static double bench_add(uint32_t priority)
{
	bench_tree_t<settings_t> tree(1);
	bench_context_t<settings_t> context(tree, 0);
	std::vector<small_job_t> jobs(k_batch_size);
	total_t total;
	while (!total.is_done())
	{
		const auto start = bench_clock_t::now();
		add_all<settings_t>(tree, context, jobs.data(), k_batch_size, priority);
		total.add(seconds_between(start, bench_clock_t::now()), k_batch_size);
		remove_all<settings_t>(tree, context);
	}
	return total.ns_per_op();
}

static NOINLINE void add_runs(tree_t& tree, context_t& context, joblet_t* const* jobs, uint32_t run_length)
{
	for (uint32_t index = 0; index < k_batch_size; index += run_length)
		tree.add(context, jobs + index, run_length, k_normal);
}

// Time per joblet of adds in runs, to compare with `bm_add`.
//
// A run of 1 is the control: what it takes more than `bm_add` is the price of the interface. A leaf holds 64 entries,
// so a longer run is split, which is part of the measurement. The pointers are collected before the clock starts, but
// reading them is part of the cost.
static double bench_add_batch(uint32_t run_length)
{
	tree_t tree(1);
	context_t context(tree, 0);
	std::vector<small_job_t> jobs(k_batch_size);
	std::vector<joblet_t*> pointers;
	for (small_job_t& job : jobs)
		pointers.push_back(&job);
	total_t total;
	while (!total.is_done())
	{
		const auto start = bench_clock_t::now();
		add_runs(tree, context, pointers.data(), run_length);
		total.add(seconds_between(start, bench_clock_t::now()), k_batch_size);
		remove_all<joblet_tree_settings_t>(tree, context);
	}
	return total.ns_per_op();
}

template<class settings_t>
static NOINLINE void run_pairs(bench_tree_t<settings_t>& tree, bench_context_t<settings_t>& context)
{
	for (uint32_t index = 0; index < k_batch_size; ++index)
	{
		// Adds back the joblet that it got, because that is not always the one that it added last.
		joblet_t* joblet = tree.try_remove(context);
		if (joblet == nullptr)
			std::abort();
		(void)tree.add(context, *joblet, k_normal);
	}
}

// Time per pair of a removal and an add, as of a task that schedules itself again.
//
// `num_resident` is the number of other joblets in the same leaf of 64 entries. With 0, every removal empties the leaf.
// With 63, the leaf never empties, so the pair is a reservation and a publish and little else.
template<class settings_t>
static double bench_pair(uint32_t num_resident)
{
	bench_tree_t<settings_t> tree(1);
	bench_context_t<settings_t> context(tree, 0);
	std::vector<small_job_t> jobs(num_resident + 1);
	// A new subtree hands out its entries in order, so all the joblets are in one leaf.
	add_all<settings_t>(tree, context, jobs.data(), num_resident + 1, k_normal);
	total_t total;
	while (!total.is_done())
	{
		const auto start = bench_clock_t::now();
		run_pairs<settings_t>(tree, context);
		total.add(seconds_between(start, bench_clock_t::now()), k_batch_size);
	}
	remove_all<settings_t>(tree, context);
	return total.ns_per_op();
}

// Time per removal from the subtree of the context, which is filled off the clock.
//
// A removal looks at one priority after the other: realtime is the first test, low the last one. With a `priority_mask`
// that is not 0, this measures the masked removal, which has a walk of its own: with all the priorities, or with the
// only one that has work.
template<class settings_t>
static double bench_remove_hit(uint32_t priority, uint32_t priority_mask)
{
	bench_tree_t<settings_t> tree(1);
	bench_context_t<settings_t> context(tree, 0);
	std::vector<small_job_t> jobs(k_batch_size);
	total_t total;
	while (!total.is_done())
	{
		add_all<settings_t>(tree, context, jobs.data(), k_batch_size, priority);
		const auto start = bench_clock_t::now();
		const uint64_t count = priority_mask == 0 ? remove_all<settings_t>(tree, context)
			: remove_all_masked<settings_t>(tree, context, priority_mask);
		// The miss that ends the loop is in the measured time. One miss in a batch of hits does not show.
		total.add(seconds_between(start, bench_clock_t::now()), count);
	}
	return total.ns_per_op();
}

template<class settings_t>
static NOINLINE void miss(bench_tree_t<settings_t>& tree, bench_context_t<settings_t>& context)
{
	for (uint32_t index = 0; index < k_batch_size; ++index)
		keep(tree.try_remove(context) != nullptr);
}

// Time per removal from an empty tree, which is what a worker does that polls for work.
//
// It looks at the subtree, at the root and for spilled joblets, and reserves nothing. A tree of a single subtree has no
// root to look at.
template<class settings_t>
static double bench_remove_miss()
{
	bench_tree_t<settings_t> tree(1);
	bench_context_t<settings_t> context(tree, 0);
	total_t total;
	while (!total.is_done())
	{
		const auto start = bench_clock_t::now();
		miss<settings_t>(tree, context);
		total.add(seconds_between(start, bench_clock_t::now()), k_batch_size);
	}
	return total.ns_per_op();
}

// The masks are arguments of a function that is not inlined, to hide their values from the optimizer.
static NOINLINE void miss_masked(tree_t& tree, context_t& context, uint32_t priority_mask, uint64_t steal_mask)
{
	for (uint32_t index = 0; index < k_batch_size; ++index)
		keep(tree.try_remove(context, priority_mask, steal_mask) != nullptr);
}

// Time per masked removal that finds nothing, with all the priorities in the mask or with one.
//
// With `is_held`, the only work is outside the steal mask. This is what a worker pays that waits before it steals from
// farther away.
static double bench_remove_miss_masked(uint32_t priority_mask, bool is_held)
{
	tree_t tree(2);
	context_t context(tree, 0);
	context_t outside_context(tree, 1);
	small_job_t outside_job;
	if (is_held)
		tree.add(outside_context, outside_job, 3);
	total_t total;
	while (!total.is_done())
	{
		const auto start = bench_clock_t::now();
		miss_masked(tree, context, priority_mask, is_held ? 0 : ~0ULL);
		total.add(seconds_between(start, bench_clock_t::now()), k_batch_size);
	}
	remove_all<joblet_tree_settings_t>(tree, outside_context);
	return total.ns_per_op();
}

// Fills the subtree of the context, and times the adds that find it full.
//
// Compare the rows with `bm_add` to see what a full tree costs:
//
// * `bm_add_borrow`: a second subtree has free entries, and every add borrows one.
// * `bm_add_evict`: the residents are less important, and every add spills one of them and takes its entry.
// * `bm_add_spill`: the residents are more important. Every add looks in vain for a joblet of low priority to evict,
//   and is spilled itself. An add at low priority would skip that search.
static double bench_add_full(uint32_t num_subtrees, uint32_t resident_priority, uint32_t added_priority)
{
	tree_t tree(num_subtrees);
	context_t context(tree, 0);
	const uint32_t capacity = tree_t::k_num_joblets_per_subtree;
	std::vector<small_job_t> jobs(capacity + k_cold_batch_size);
	total_t total;
	while (!total.is_done())
	{
		add_all<joblet_tree_settings_t>(tree, context, jobs.data(), capacity, resident_priority);
		const auto start = bench_clock_t::now();
		add_all<joblet_tree_settings_t>(tree, context, jobs.data() + capacity, k_cold_batch_size, added_priority);
		total.add(seconds_between(start, bench_clock_t::now()), k_cold_batch_size);
		remove_all<joblet_tree_settings_t>(tree, context);
	}
	return total.ns_per_op();
}

static NOINLINE uint64_t remove_some(tree_t& tree, context_t& context, uint32_t num_attempts)
{
	uint64_t count = 0;
	for (uint32_t index = 0; index < num_attempts; ++index)
		count += tree.try_remove(context) != nullptr ? 1 : 0;
	return count;
}

// Time per removal while joblets wait on a spill list: every one hands its entry to a spilled joblet, and publishes
// that. Compare with `bm_remove_hit`.
static double bench_remove_drains_spill()
{
	tree_t tree(1);
	context_t context(tree, 0);
	const uint32_t capacity = tree_t::k_num_joblets_per_subtree;
	std::vector<small_job_t> jobs(capacity + k_cold_batch_size);
	total_t total;
	while (!total.is_done())
	{
		add_all<joblet_tree_settings_t>(tree, context, jobs.data(), capacity, 0);
		add_all<joblet_tree_settings_t>(tree, context, jobs.data() + capacity, k_cold_batch_size, k_normal);
		const auto start = bench_clock_t::now();
		const uint64_t count = remove_some(tree, context, k_cold_batch_size);
		total.add(seconds_between(start, bench_clock_t::now()), count);
		remove_all<joblet_tree_settings_t>(tree, context);
	}
	return total.ns_per_op();
}

// Raises 64 waiting joblets per call, in a tree with one more important joblet. Time per raised joblet.
static double bench_boost()
{
	tree_t tree(1);
	context_t context(tree, 0);
	tree_t::boost_context_t boost_context(tree);
	std::vector<small_job_t> jobs(k_batch_size + 1);
	total_t total;
	while (!total.is_done())
	{
		// This one keeps the others waiting. A boost does nothing for work that has nothing more important before it.
		tree.add(context, jobs[k_batch_size], 0);
		add_all<joblet_tree_settings_t>(tree, context, jobs.data(), k_batch_size, 3);
		uint64_t num_boosted = 0;
		const auto start = bench_clock_t::now();
		for (uint32_t index = 0; index < 32; ++index)
			num_boosted += tree.boost_n(boost_context, 64);
		total.add(seconds_between(start, bench_clock_t::now()), num_boosted);
		remove_all<joblet_tree_settings_t>(tree, context);
	}
	return total.ns_per_op();
}

//////////////////////////////////////////////////////////////////////////
// Several threads

// One thread adds a batch, another one steals it all: the cost of a steal from a warm line of another core.
//
// The subtree of the thief is empty, so every call goes on to the root and pulls the lines of the leaf over. The rows
// differ in the masks on the way: those of the root alone, of the root and one domain, or of the root and a domain per
// thread, where a drain clears two levels.
template<class settings_t>
static double bench_steal(const uint32_t* domains, uint32_t num_domains)
{
	std::unique_ptr<bench_tree_t<settings_t>> tree;
	if constexpr (joblet::joblet_impl::k_is_multi_domain<settings_t>)
		tree = std::make_unique<bench_tree_t<settings_t>>(domains, num_domains);
	else
		tree = std::make_unique<bench_tree_t<settings_t>>(2U);
	(void)domains;
	(void)num_domains;
	std::vector<small_job_t> jobs(k_batch_size);
	spin_barrier_t barrier(2);
	std::atomic<bool> is_done{ false };
	total_t total;
	parallel(2, [&](uint32_t thread_index)
	{
		bench_context_t<settings_t> context(*tree, thread_index);
		while (true)
		{
			if (thread_index == 0)
				add_all<settings_t>(*tree, context, jobs.data(), k_batch_size, k_normal);
			barrier.wait();
			if (thread_index == 1)
			{
				const auto start = bench_clock_t::now();
				const uint64_t count = remove_all<settings_t>(*tree, context);
				total.add(seconds_between(start, bench_clock_t::now()), count);
				is_done.store(total.is_done(), std::memory_order_relaxed);
			}
			barrier.wait();
			if (is_done.load(std::memory_order_relaxed))
				break;
		}
	});
	return total.ns_per_op();
}

// A xorshift generator, which stays in a register and costs little.
static uint32_t next_random(uint32_t& state)
{
	state ^= state << 13;
	state ^= state >> 17;
	state ^= state << 5;
	return state;
}

// The priorities that an add draws from: all normal, a frame of a game with 1 realtime, 2 high, 8 normal and 5 low, and
// a quarter of each, which is the worst case for the contention on the masks.
static const uint32_t k_mixes[3][16] =
{
	{ 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 },
	{ 0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3 },
	{ 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3 },
};

// Removes a joblet and adds it back until the deadline. Returns the number of pairs.
template<class settings_t, bool is_mixed>
static NOINLINE uint64_t run_window(bench_tree_t<settings_t>& tree, bench_context_t<settings_t>& context, const uint32_t* mix, uint32_t random, bench_clock_t::time_point deadline)
{
	uint64_t num_ops = 0;
	do
	{
		for (uint32_t index = 0; index < k_ops_per_deadline_check; ++index)
		{
			joblet_t* joblet = nullptr;
			while (joblet == nullptr)
				joblet = tree.try_remove(context);
			// A new priority for every add. If the joblets kept theirs, only the most important ones would go around,
			// and the others would sit in the tree.
			(void)tree.add(context, *joblet, is_mixed ? mix[next_random(random) % 16] : k_normal);
		}
		num_ops += k_ops_per_deadline_check;
	} while (bench_clock_t::now() < deadline);
	return num_ops;
}

// Every thread removes a joblet and adds it back for a fixed time. Returns the time divided by the pairs of all the
// threads: the inverse of the throughput.
//
// The window has a fixed time and not a fixed number of pairs. Otherwise, the threads that finish first would spin at
// the barrier and take the cores from the late ones.
//
// With a subtree per thread, every thread finds its work at home. `num_resident` joblets per thread fill one leaf (64)
// or a quarter of the subtree (1024), or leave a leaf that every removal empties (1). With one subtree for all
// (`bm_scaling_aliased`), the threads walk the same masks and race for the same joblets.
//
// With a mix, removals take the important work first, so the residents drift toward the lower priorities.
template<class settings_t, bool is_mixed = false>
static double bench_scaling(uint32_t num_threads, uint32_t num_subtrees, uint32_t num_resident, uint32_t mix = 0)
{
	bench_tree_t<settings_t> tree(num_subtrees);
	std::vector<job_t> jobs(size_t(num_threads) * num_resident);
	spin_barrier_t barrier(num_threads);
	std::vector<padded_t<uint64_t>> counts(num_threads);
	std::atomic<int64_t> deadline{ 0 };
	double seconds = 0.0;
	parallel(num_threads, [&](uint32_t thread_index)
	{
		bench_context_t<settings_t> context(tree, thread_index);
		uint32_t random = thread_index + 1;
		for (uint32_t index = 0; index < num_resident; ++index)
			(void)tree.add(context, jobs[thread_index * num_resident + index], is_mixed ? k_mixes[mix][next_random(random) % 16] : k_normal);
		barrier.wait();
		const auto start = bench_clock_t::now();
		const auto end = start + std::chrono::duration_cast<bench_clock_t::duration>(std::chrono::duration<double>(g_min_seconds));
		counts[thread_index].value = run_window<settings_t, is_mixed>(tree, context, k_mixes[mix], random, end);
		barrier.wait();
		if (thread_index == 0)
			seconds = seconds_between(start, bench_clock_t::now());
		barrier.wait();
		while (tree.try_remove(context) != nullptr)
			;
	});
	bench_context_t<settings_t> context(tree, 0);
	while (tree.try_remove(context) != nullptr)
		;
	uint64_t num_ops = 0;
	for (const padded_t<uint64_t>& count : counts)
		num_ops += count.value;
	return seconds * 1.0e9 / double(num_ops);
}

// One thread or all of them add `burst` joblets each, and then the consumers drain the tree together.
//
// With one producer (`bm_scaling_steal`), the subtrees of the consumers are empty, so every removal goes through the
// root and contends for the leaves of the producer. Its batch fits in one subtree, so no add has to borrow.
//
// With a burst per thread (`bm_scaling_burst`), this is the time to get the tree empty, as with the bursts of a real
// program. A removal sees in the masks of the root that nothing is left, whatever the size of the burst was.
//
// Only the drain is measured. The barrier makes sure that everything is in the tree before it starts.
static double bench_drain(uint32_t num_threads, uint32_t num_producers, uint32_t burst)
{
	tree_t tree(num_threads);
	std::vector<job_t> jobs(size_t(num_producers) * burst);
	spin_barrier_t barrier(num_threads);
	std::atomic<bool> is_done{ false };
	total_t total;
	parallel(num_threads, [&](uint32_t thread_index)
	{
		context_t context(tree, thread_index);
		const bool is_consumer = num_producers == num_threads || thread_index != 0;
		while (true)
		{
			if (thread_index < num_producers)
				for (uint32_t index = 0; index < burst; ++index)
					tree.add(context, jobs[thread_index * burst + index], k_normal);
			barrier.wait();
			const auto start = bench_clock_t::now();
			if (is_consumer)
			{
				// One miss is not enough: a removal can lose a race while there is work left.
				for (uint32_t attempt = 0; attempt < k_max_drain_attempts; ++attempt)
					if (tree.try_remove(context) != nullptr)
						attempt = 0;
			}
			barrier.wait();
			if (thread_index == 0)
			{
				total.add(seconds_between(start, bench_clock_t::now()), jobs.size());
				is_done.store(total.is_done(), std::memory_order_relaxed);
			}
			while (tree.try_remove(context) != nullptr)
				;
			barrier.wait();
			if (is_done.load(std::memory_order_relaxed))
				break;
		}
	});
	return total.ns_per_op();
}

// Every thread fills its own subtree, and then adds more important joblets at the same time as the others.
static double bench_evict_contended(uint32_t num_threads)
{
	tree_t tree(num_threads);
	const uint32_t capacity = tree_t::k_num_joblets_per_subtree;
	const uint32_t num_per_thread = capacity + k_batch_size;
	std::vector<job_t> jobs(size_t(num_threads) * num_per_thread);
	spin_barrier_t barrier(num_threads);
	std::atomic<bool> is_done{ false };
	total_t total;
	parallel(num_threads, [&](uint32_t thread_index)
	{
		context_t context(tree, thread_index);
		job_t* own_jobs = jobs.data() + size_t(thread_index) * num_per_thread;
		while (true)
		{
			// Hands the cached entries back, so that the subtrees have no free entry left once they are filled.
			context.flush();
			barrier.wait();
			for (uint32_t index = 0; index < capacity; ++index)
				tree.add(context, own_jobs[index], 3);
			barrier.wait();
			const auto start = bench_clock_t::now();
			// Every subtree is full since the last barrier. Without it, an add could borrow an entry from a slower
			// thread.
			for (uint32_t index = capacity; index < num_per_thread; ++index)
				tree.add(context, own_jobs[index], 1);
			barrier.wait();
			if (thread_index == 0)
			{
				total.add(seconds_between(start, bench_clock_t::now()), uint64_t(num_threads) * k_batch_size);
				is_done.store(total.is_done(), std::memory_order_relaxed);
			}
			barrier.wait();
			for (uint32_t attempt = 0; attempt < k_max_drain_attempts; ++attempt)
				if (tree.try_remove(context) != nullptr)
					attempt = 0;
			barrier.wait();
			while (tree.try_remove(context) != nullptr)
				;
			barrier.wait();
			if (is_done.load(std::memory_order_relaxed))
				break;
		}
	});
	return total.ns_per_op();
}

// A binary tree of jobs: running one adds its two children. Time per job.
//
// The threads share the tree of jobs, and get their part of it by stealing. Misses are normal while few jobs are ready,
// so the end of a round is a count of the leaves and not a number of misses.
static double bench_fork_join(uint32_t num_threads)
{
	static constexpr uint32_t k_num_jobs = (1U << 15) - 1;
	tree_t tree(num_threads);
	std::vector<job_t> jobs(k_num_jobs);
	for (uint32_t index = 0; index < k_num_jobs; ++index)
		jobs[index].index = index;
	spin_barrier_t barrier(num_threads);
	padded_t<std::atomic<uint32_t>> num_leaves_left;
	padded_t<std::atomic<bool>> is_done;
	// Thread 0 writes the total, which is on its own stack in bench.rs.
	padded_t<total_t> total;
	parallel(num_threads, [&](uint32_t thread_index)
	{
		context_t context(tree, thread_index);
		while (true)
		{
			if (thread_index == 0)
				num_leaves_left.value.store(k_num_jobs / 2 + 1, std::memory_order_relaxed);
			barrier.wait();
			const auto start = bench_clock_t::now();
			if (thread_index == 0)
				// In the measured time, because it is part of the traversal.
				tree.add(context, jobs[0], k_normal);
			while (num_leaves_left.value.load(std::memory_order_acquire) != 0)
			{
				while (joblet_t* joblet = tree.try_remove(context))
				{
					const uint32_t index = static_cast<job_t*>(joblet)->index;
					if (index < k_num_jobs / 2)
					{
						tree.add(context, jobs[2 * index + 1], k_normal);
						tree.add(context, jobs[2 * index + 2], k_normal);
					}
					else
						num_leaves_left.value.fetch_sub(1, std::memory_order_acq_rel);
				}
			}
			barrier.wait();
			if (thread_index == 0)
			{
				total.value.add(seconds_between(start, bench_clock_t::now()), k_num_jobs);
				is_done.value.store(total.value.is_done(), std::memory_order_relaxed);
			}
			barrier.wait();
			if (is_done.value.load(std::memory_order_relaxed))
				break;
		}
	});
	return total.value.ns_per_op();
}

// A stencil of 64 jobs a step: a job runs once its three neighbors of the step before did. Time per job.
//
// A job adds the ones that it makes ready, so the number of joblets in the tree goes up and down. Misses are normal
// between two steps. Adding the first step is in the measured time, which is less than 1% of the jobs.
static double bench_task_graph_stencil(uint32_t num_threads)
{
	static constexpr uint32_t k_width = 64;
	static constexpr uint32_t k_num_steps = 256;
	static constexpr uint32_t k_num_jobs = k_width * k_num_steps;
	tree_t tree(num_threads);
	std::vector<job_t> jobs(k_num_jobs);
	for (uint32_t index = 0; index < k_num_jobs; ++index)
		jobs[index].index = index;
	spin_barrier_t barrier(num_threads);
	padded_t<std::atomic<uint32_t>> num_last_left;
	padded_t<std::atomic<bool>> is_done;
	// Thread 0 writes the total, which is on its own stack in bench.rs.
	padded_t<total_t> total;
	parallel(num_threads, [&](uint32_t thread_index)
	{
		context_t context(tree, thread_index);
		while (true)
		{
			if (thread_index == 0)
			{
				for (job_t& job : jobs)
					job.num_pending.store(3, std::memory_order_relaxed);
				num_last_left.value.store(k_width, std::memory_order_relaxed);
			}
			barrier.wait();
			const auto start = bench_clock_t::now();
			if (thread_index == 0)
				for (uint32_t index = 0; index < k_width; ++index)
					tree.add(context, jobs[index], k_normal);
			while (num_last_left.value.load(std::memory_order_acquire) != 0)
			{
				while (joblet_t* joblet = tree.try_remove(context))
				{
					const uint32_t index = static_cast<job_t*>(joblet)->index;
					const uint32_t column = index % k_width;
					const uint32_t next_step = index - column + k_width;
					if (next_step < k_num_jobs)
					{
						for (uint32_t offset = 0; offset < 3; ++offset)
						{
							job_t& next = jobs[next_step + (column + k_width - 1 + offset) % k_width];
							// Release publishes what this job wrote. Acquire shows the last of the three what the
							// others wrote, before it adds the next job.
							if (next.num_pending.fetch_sub(1, std::memory_order_acq_rel) == 1)
								tree.add(context, next, k_normal);
						}
					}
					else
						num_last_left.value.fetch_sub(1, std::memory_order_acq_rel);
				}
			}
			barrier.wait();
			if (thread_index == 0)
			{
				total.value.add(seconds_between(start, bench_clock_t::now()), k_num_jobs);
				is_done.value.store(total.value.is_done(), std::memory_order_relaxed);
			}
			barrier.wait();
			if (is_done.value.load(std::memory_order_relaxed))
				break;
		}
	});
	return total.value.ns_per_op();
}

// Producers add while one consumer removes. Time per joblet.
//
// The consumer has a subtree of its own that stays empty, so it steals every joblet, while the producers add to theirs.
// In a tree of a single subtree, all the threads share that one, and there is no root level.
template<class settings_t>
static double bench_mpsc(uint32_t num_producers)
{
	static constexpr uint32_t k_num_per_producer = 1024;
	bench_tree_t<settings_t> tree(num_producers + 1);
	std::vector<job_t> jobs(size_t(num_producers) * k_num_per_producer);
	spin_barrier_t barrier(num_producers + 1);
	std::atomic<bool> is_done{ false };
	total_t total;
	parallel(num_producers + 1, [&](uint32_t thread_index)
	{
		bench_context_t<settings_t> context(tree, thread_index);
		while (true)
		{
			barrier.wait();
			if (thread_index == 0)
			{
				const auto start = bench_clock_t::now();
				uint64_t count = 0;
				while (count < jobs.size())
					count += tree.try_remove(context) != nullptr ? 1 : 0;
				total.add(seconds_between(start, bench_clock_t::now()), count);
				is_done.store(total.is_done(), std::memory_order_relaxed);
			}
			else
			{
				job_t* own_jobs = jobs.data() + size_t(thread_index - 1) * k_num_per_producer;
				for (uint32_t index = 0; index < k_num_per_producer; ++index)
					(void)tree.add(context, own_jobs[index], k_normal);
			}
			barrier.wait();
			if (is_done.load(std::memory_order_relaxed))
				break;
		}
	});
	return total.ns_per_op();
}

static void run_all()
{
	using default_t = joblet_tree_settings_t;
	const auto text = [](const char* name, uint32_t value) { return std::string(name) + std::to_string(value); };

	for (uint32_t priority = 0; priority < 4; ++priority)
		row(text("bm_add/priority:", priority), [&]() { return bench_add<default_t>(priority); });
	row("bm_topology_add/single_subtree", []() { return bench_add<single_t>(k_normal); });
	row("bm_topology_add/multi_domain", []() { return bench_add<multi_t>(k_normal); });
	// Every length divides the batch size, so that each row adds as many joblets.
	for (uint32_t run_length : { 1U, 8U, 64U, 256U })
		row(text("bm_add_batch/run:", run_length), [&]() { return bench_add_batch(run_length); });
	for (uint32_t resident : { 0U, 63U })
	{
		row(text("bm_add_remove_pair/resident:", resident), [&]() { return bench_pair<default_t>(resident); });
		row(text("bm_topology_pair/single_subtree/resident:", resident), [&]() { return bench_pair<single_t>(resident); });
		row(text("bm_topology_pair/multi_domain/resident:", resident), [&]() { return bench_pair<multi_t>(resident); });
		row(text("bm_idle_wake_pair/resident:", resident), [&]() { return bench_pair<idle_t>(resident); });
		row(text("bm_starved_pair/resident:", resident), [&]() { return bench_pair<starved_t>(resident); });
	}
	for (uint32_t priority = 0; priority < 4; ++priority)
		row(text("bm_remove_hit/priority:", priority), [&]() { return bench_remove_hit<default_t>(priority, 0); });
	row("bm_topology_remove_hit/single_subtree", []() { return bench_remove_hit<single_t>(k_normal, 0); });
	row("bm_topology_remove_hit/multi_domain", []() { return bench_remove_hit<multi_t>(k_normal, 0); });
	row("bm_remove_hit_masked/all", []() { return bench_remove_hit<default_t>(k_normal, 15); });
	row("bm_remove_hit_masked/one", []() { return bench_remove_hit<default_t>(k_normal, 1U << k_normal); });
	row("bm_remove_miss", []() { return bench_remove_miss<default_t>(); });
	row("bm_topology_remove_miss/single_subtree", []() { return bench_remove_miss<single_t>(); });
	row("bm_topology_remove_miss/multi_domain", []() { return bench_remove_miss<multi_t>(); });
	row("bm_remove_miss_masked/all", []() { return bench_remove_miss_masked(15, false); });
	row("bm_remove_miss_masked/one", []() { return bench_remove_miss_masked(8, false); });
	row("bm_remove_miss_masked/held", []() { return bench_remove_miss_masked(15, true); });
	row("bm_add_borrow", []() { return bench_add_full(2, k_normal, k_normal); });
	row("bm_add_evict", []() { return bench_add_full(1, 3, 0); });
	row("bm_add_spill", []() { return bench_add_full(1, 0, k_normal); });
	row("bm_remove_drains_spill", []() { return bench_remove_drains_spill(); });
	row("bm_boost_n", []() { return bench_boost(); });

	static const uint32_t one_domain[] = { 2 };
	static const uint32_t two_domains[] = { 1, 1 };
	row("bm_domain_steal/single_domain", []() { return bench_steal<default_t>(nullptr, 0); });
	row("bm_domain_steal/multi_one_domain", []() { return bench_steal<multi_t>(one_domain, 1); });
	row("bm_domain_steal/multi_per_thread", []() { return bench_steal<multi_t>(two_domains, 2); });

	const uint32_t num_processors = std::max(std::thread::hardware_concurrency(), 2U);
	std::vector<uint32_t> thread_counts = { 2, num_processors / 4, num_processors / 2, num_processors };
	thread_counts.erase(std::remove_if(thread_counts.begin(), thread_counts.end(), [](uint32_t count) { return count < 2; }), thread_counts.end());
	thread_counts.erase(std::unique(thread_counts.begin(), thread_counts.end()), thread_counts.end());

	for (uint32_t threads : thread_counts)
	{
		const std::string suffix = text("/threads:", threads);
		row("bm_scaling_local/joblets:64" + suffix, [&]() { return bench_scaling<default_t>(threads, threads, 64); });
		row("bm_scaling_local/joblets:1024" + suffix, [&]() { return bench_scaling<default_t>(threads, threads, 1024); });
		row("bm_scaling_local/joblets:1" + suffix, [&]() { return bench_scaling<default_t>(threads, threads, 1); });
		row("bm_domain_scaling_local/joblets:64" + suffix, [&]() { return bench_scaling<multi_t>(threads, threads, 64); });
		row("bm_scaling_aliased/subtrees:1/joblets:64" + suffix, [&]() { return bench_scaling<default_t>(threads, 1, 64); });
		row("bm_priority_mix/mixed" + suffix, [&]() { return bench_scaling<default_t, true>(threads, threads, 64, 1); });
		row("bm_priority_mix/spread" + suffix, [&]() { return bench_scaling<default_t, true>(threads, threads, 64, 2); });
		row("bm_scaling_steal" + suffix, [&]() { return bench_drain(threads, 1, k_batch_size); });
		row("bm_scaling_burst/burst:512" + suffix, [&]() { return bench_drain(threads, threads, 512); });
		row("bm_add_evict_contended" + suffix, [&]() { return bench_evict_contended(threads); });
		row("bm_fork_join" + suffix, [&]() { return bench_fork_join(threads); });
		row("bm_task_graph_stencil" + suffix, [&]() { return bench_task_graph_stencil(threads); });
		row("bm_mpsc/single_subtree" + suffix, [&]() { return bench_mpsc<single_t>(threads - 1); });
		row("bm_mpsc/single_domain" + suffix, [&]() { return bench_mpsc<default_t>(threads - 1); });
	}
}

// Usage: bench [filter | =name] [seconds]
int main(int argc, char** argv)
{
	if (argc > 1)
	{
		g_is_exact = argv[1][0] == '=';
		g_filter = argv[1] + (g_is_exact ? 1 : 0);
	}
	if (argc > 2)
		g_min_seconds = std::atof(argv[2]);
	run_all();
	return 0;
}
