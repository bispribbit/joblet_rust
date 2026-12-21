// The C++ side of `joblet_bench trace`: the same random operations on the same kinds of trees, on one thread. Keep it
// in step with crates/joblet_bench/src/trace.rs.

#include <joblet/joblet_tree.h>

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace joblet;

struct random_t
{
	uint32_t state = 0x9E3779B9U;

	uint32_t next()
	{
		state ^= state << 13;
		state ^= state >> 17;
		state ^= state << 5;
		return state;
	}

	uint32_t below(uint32_t end) { return next() % end; }

	uint64_t next_u64()
	{
		const uint64_t high = next();
		return (high << 32) | next();
	}
};

struct hash_t
{
	uint64_t state = 0;

	void add(uint64_t value)
	{
		state = (state ^ value) * 0x9E3779B97F4A7C15ULL;
		state ^= state >> 29;
	}
};

struct run_t
{
	const char* name;
	uint32_t num_contexts;
	uint32_t num_operations;
};

static std::string g_filter;
static uint32_t g_every = 0;

template<uint32_t num_priorities, class settings_t>
struct trace_t
{
	using tree_t = joblet_tree_t<num_priorities, settings_t>;
	using context_t = typename tree_t::thread_context_t;
	using handle_t = typename tree_t::joblet_handle_t;

	random_t random;
	hash_t hash;
	std::vector<joblet_t> pool;
	std::vector<uint32_t> free_list;
	uint64_t num_added = 0;
	uint32_t max_spilled = 0;

	explicit trace_t(uint32_t num_joblets) : pool(num_joblets)
	{
		for (uint32_t index = 0; index < num_joblets; ++index)
			free_list.push_back(index);
	}

	bool take(handle_t& out_handle)
	{
		if (free_list.empty())
			return false;

		const uint32_t index = free_list.back();
		free_list.pop_back();
		num_added++;

		if constexpr (settings_t::k_joblet_tags)
			out_handle = make_joblet_ptr(pool[index], random.below(8));
		else
			out_handle = &pool[index];

		return true;
	}

	void put_back(handle_t handle)
	{
		if (!handle)
		{
			hash.add(~0ULL);
			return;
		}

		joblet_t* joblet = nullptr;
		uint32_t tag = 0;

		if constexpr (settings_t::k_joblet_tags)
		{
			joblet = get_joblet(handle);
			tag = get_joblet_tag(handle);
		}
		else
			joblet = handle;

		const uint32_t index = static_cast<uint32_t>(joblet - pool.data());
		hash.add((uint64_t(index) << 3) | tag);
		free_list.push_back(index);
	}

	void add(tree_t& tree, context_t& context, handle_t handle, uint32_t priority)
	{
		if constexpr (settings_t::k_idle_wake)
			hash.add(tree.add(context, arg(handle), priority));
		else
		{
			tree.add(context, arg(handle), priority);
			hash.add(0);
		}
	}

	static typename tree_t::joblet_arg_t arg(handle_t handle)
	{
		if constexpr (settings_t::k_joblet_tags)
			return handle;
		else
			return *handle;
	}

	uint64_t idle(tree_t& tree, context_t& context)
	{
		if constexpr (settings_t::k_idle_wake)
		{
			switch (random.below(4))
			{
			case 0:
			case 1:
				tree.announce_idle(context);
				return 1;
			case 2:
				return tree.cancel_idle(context) ? 1 : 0;
			default:
			{
				const uint64_t preferred_mask = random.next_u64();
				const uint64_t eligible_mask = random.next_u64() | 1;
				return tree.claim_idle_worker(tree.get_idle_mask(), preferred_mask, eligible_mask);
			}
			}
		}
		else
			return 0;
	}

	void add_stats(tree_t& tree, std::vector<std::unique_ptr<context_t>>& contexts)
	{
		for (auto& context : contexts)
			context->flush();

		const auto stats = tree.get_stats();

		for (uint32_t count : stats.num_joblets)
			hash.add(count);

		hash.add(stats.num_total_joblets);
		hash.add(stats.num_spilled_joblets);
		hash.add(stats.num_free_entries);
		max_spilled = std::max(max_spilled, stats.num_spilled_joblets);
	}
};

template<uint32_t num_priorities, class settings_t, class... args_t>
static void run_tree(const run_t& run, args_t... args)
{
	using trace_type = trace_t<num_priorities, settings_t>;
	using tree_t = typename trace_type::tree_t;
	using context_t = typename trace_type::context_t;
	using handle_t = typename trace_type::handle_t;

	if (!g_filter.empty() && g_filter != run.name)
		return;

	tree_t tree(args...);
	const uint32_t num_subtrees = tree.get_stats().num_subtrees;
	const uint32_t capacity = num_subtrees * tree_t::k_num_joblets_per_subtree;

	trace_type trace(capacity + capacity / 3 + 8);

	{
		auto boost_n = [&, boost_context = [&]
		{
			if constexpr (num_priorities > 2)
				return std::make_unique<typename tree_t::boost_context_t>(tree);
			else
				return 0;
		}()]([[maybe_unused]] uint32_t num_joblets) mutable -> uint32_t
		{
			if constexpr (num_priorities > 2)
				return tree.boost_n(*boost_context, num_joblets);
			else
				return 0;
		};

		std::vector<std::unique_ptr<context_t>> contexts;
		for (uint32_t index = 0; index < run.num_contexts; ++index)
			contexts.push_back(std::make_unique<context_t>(tree, index * 3 % num_subtrees));

		const uint32_t phase_length = run.num_operations / 12;
		std::vector<handle_t> batch;

		for (uint32_t operation = 0; operation < run.num_operations; ++operation)
		{
			const uint32_t phase = operation / phase_length % 4;
			const uint32_t add_percentage = phase == 0 ? 80 : (phase == 2 ? 10 : 50);

			random_t& random = trace.random;
			context_t& context = *contexts[random.below(run.num_contexts)];
			const uint32_t choice = random.below(100);

			if (choice < add_percentage)
			{
				const uint32_t priority = random.below(num_priorities);
				handle_t handle;

				if (choice % 8 == 0)
				{
					const uint32_t count = random.below(100);

					batch.clear();
					while (batch.size() < count && trace.take(handle))
						batch.push_back(handle);

					if constexpr (settings_t::k_idle_wake)
						trace.hash.add(tree.add(context, batch.data(), uint32_t(batch.size()), priority));
					else
					{
						tree.add(context, batch.data(), uint32_t(batch.size()), priority);
						trace.hash.add(0);
					}
				}
				else if (trace.take(handle))
					trace.add(tree, context, handle, priority);
			}
			else
			{
				switch (random.below(24))
				{
				case 0:
				case 1:
				case 2:
				{
					const uint32_t priority_mask = random.next();
					const uint64_t steal_mask_0 = random.next_u64();
					const uint64_t steal_mask_1 = random.next_u64();
					trace.put_back(tree.try_remove(context, priority_mask, steal_mask_0 & steal_mask_1));
					break;
				}
				case 3:
				{
					const uint32_t priority_mask = random.next();
					const uint64_t steal_mask = random.next_u64();
					trace.put_back(tree.try_remove_final(context, priority_mask, steal_mask));
					break;
				}
				case 4:
					trace.hash.add(boost_n(random.below(40)));
					break;
				case 5:
				{
					const uint32_t priority_mask = random.next();
					const uint32_t priority = random.below(num_priorities + 1);
					trace.hash.add(uint64_t(tree.contains(priority_mask)) | (uint64_t(tree.empty()) << 1)
						| (uint64_t(tree.contains_below(priority)) << 2));
					break;
				}
				case 6:
					context.flush();
					break;
				case 7:
					trace.hash.add(trace.idle(tree, context));
					break;
				default:
					trace.put_back(tree.try_remove(context));
					break;
				}
			}

			if (operation % (phase_length / 2) == 0)
				trace.add_stats(tree, contexts);

			if (g_every != 0 && operation % g_every == 0)
				std::printf("%u %016" PRIx64 "\n", operation, trace.hash.state);
		}

		while (handle_t handle = tree.try_remove(*contexts[0]))
			trace.put_back(handle);

		trace.add_stats(tree, contexts);
	}

	const auto cascades = tree.get_cascade_stats();
	std::printf("%s %016" PRIx64 " added %" PRIu64 " spilled %u evicted %" PRIu64 " cascades %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
		run.name, trace.hash.state, trace.num_added, trace.max_spilled, uint64_t(tree.get_stats().num_evictions),
		uint64_t(cascades.num_publish_to_subtree), uint64_t(cascades.num_publish_to_root),
		uint64_t(cascades.num_clear_to_subtree), uint64_t(cascades.num_clear_to_root));
}

template<uint32_t num_leaves, uint32_t num_joblets>
struct sized_t : joblet_tree_settings_t
{
	static constexpr uint32_t k_num_leaf_nodes_per_subtree = num_leaves;
	static constexpr uint32_t k_num_joblets_per_leaf_node = num_joblets;
};

using default_t = joblet_tree_settings_t;
struct flipped_t : sized_t<16, 64>
{
	static constexpr bool k_free_entry_release_cache = false;
	static constexpr bool k_free_entry_cache_by_pointer = true;
	static constexpr bool k_defer_cached_leaf_clear = false;
	static constexpr bool k_split_drain = false;
	static constexpr bool k_relaxed_priority_walk = true;
	static constexpr uint32_t k_boost_spilled_first_period = 1;
};
struct by_pointer_t : sized_t<2, 32>
{
	static constexpr bool k_free_entry_cache_by_pointer = true;
};
using small_t = sized_t<4, 8>;
using tiny_t = sized_t<1, 1>;
struct starved_t : sized_t<4, 8>
{
	static constexpr bool k_joblet_tags = true;
	static constexpr uint32_t k_starved_removal_period = 3;
};
struct idle_t : sized_t<4, 16>
{
	static constexpr bool k_joblet_tags = true;
	static constexpr bool k_idle_wake = true;
};
struct single_t : sized_t<8, 16>
{
	static constexpr joblet_tree_topology_t k_topology = joblet_tree_topology_t::single_subtree;
};
struct single_starved_idle_t : sized_t<8, 8>
{
	static constexpr joblet_tree_topology_t k_topology = joblet_tree_topology_t::single_subtree;
	static constexpr bool k_joblet_tags = true;
	static constexpr bool k_idle_wake = true;
	static constexpr uint32_t k_starved_removal_period = 4;
};
struct domains_t : sized_t<4, 8>
{
	static constexpr joblet_tree_topology_t k_topology = joblet_tree_topology_t::multi_domain;
};
struct domains_starved_idle_t : sized_t<2, 8>
{
	static constexpr joblet_tree_topology_t k_topology = joblet_tree_topology_t::multi_domain;
	static constexpr bool k_joblet_tags = true;
	static constexpr bool k_idle_wake = true;
	static constexpr uint32_t k_starved_removal_period = 5;
	static constexpr bool k_split_drain = false;
	static constexpr bool k_defer_cached_leaf_clear = false;
};

int main(int argc, char** argv)
{
	if (argc > 1)
		g_filter = argv[1];
	if (argc > 2)
		g_every = uint32_t(std::atoi(argv[2]));

	static const uint32_t domains[] = { 3, 1, 4, 2 };
	static const uint32_t idle_domains[] = { 2, 5, 1, 3 };

	run_tree<4, default_t>({ "default_4", 5, 600000 }, 4U);
	run_tree<1, default_t>({ "default_1", 3, 300000 }, 2U);
	run_tree<15, default_t>({ "default_15", 3, 300000 }, 2U);
	run_tree<4, flipped_t>({ "flipped_4", 5, 400000 }, 4U);
	run_tree<3, by_pointer_t>({ "by_pointer_3", 7, 300000 }, 64U);
	run_tree<4, small_t>({ "small_4", 6, 300000 }, 5U);
	run_tree<2, small_t>({ "small_2", 6, 300000 }, 5U);
	run_tree<5, tiny_t>({ "tiny_5", 4, 300000 }, 3U);
	run_tree<4, starved_t>({ "starved_4", 6, 300000 }, 5U);
	run_tree<8, starved_t>({ "starved_8", 6, 300000 }, 5U);
	run_tree<4, idle_t>({ "idle_4", 6, 300000 }, 7U);
	run_tree<4, single_t>({ "single_4", 3, 300000 }, 1U);
	run_tree<5, single_starved_idle_t>({ "single_starved_idle_5", 3, 300000 }, 9U);
	run_tree<4, domains_t>({ "domains_4", 6, 300000 }, static_cast<const uint32_t*>(domains), 4U);
	run_tree<4, domains_t>({ "domains_uniform_4", 9, 600000 }, 130U);
	run_tree<4, domains_starved_idle_t>({ "domains_starved_idle_4", 8, 300000 }, static_cast<const uint32_t*>(idle_domains), 4U);

	return 0;
}
