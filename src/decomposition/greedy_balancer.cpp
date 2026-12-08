// ============================================================================
//  greedy_balancer.cpp — Weight-descending greedy block-to-rank assignment
// ============================================================================

#include <OpenCAL/decomposition/greedy_balancer.hpp>
#include <OpenCAL/core/registry.hpp>

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

namespace opencal::decomposition {

// ============================================================================
//  Helper: count fluid nodes in a block
// ============================================================================

// count_fluid_nodes_in_block → BlockDomain::count_fluid_nodes (shared utility)

// ============================================================================
//  GreedyBalancer::assign
// ============================================================================

std::vector<std::vector<core::Index>> GreedyBalancer::assign(
    const domain::BlockForest& forest,
    int mpi_size,
    const domain::FlagField* flag_field) const
{
    const auto& blocks = forest.blocks();

    // 1. Compute weight per block
    using WeightedBlock = std::pair<core::Index, core::Index>;  // (id, weight)
    std::vector<WeightedBlock> weighted;
    weighted.reserve(blocks.size());
    for (auto& b : blocks) {
        core::Index w = domain::BlockDomain::count_fluid_nodes(*b, flag_field);
        weighted.emplace_back(b->block_id(), w);
    }

    // 2. Sort descending by weight (heavy blocks first → reduces fragmentation)
    std::sort(weighted.begin(), weighted.end(),
              [](const WeightedBlock& a, const WeightedBlock& b) {
                  return a.second > b.second;
              });

    // 3. Greedy: assign each block to the currently lightest rank
    std::vector<core::Index> rank_weights(static_cast<std::size_t>(mpi_size), 0);
    std::vector<std::vector<core::Index>> rank_blocks(
        static_cast<std::size_t>(mpi_size));

    for (auto& [bid, w] : weighted) {
        auto min_it = std::min_element(rank_weights.begin(), rank_weights.end());
        int target = static_cast<int>(std::distance(rank_weights.begin(), min_it));
        rank_blocks[static_cast<std::size_t>(target)].push_back(bid);
        rank_weights[static_cast<std::size_t>(target)] += w;
    }

    return rank_blocks;
}

// ============================================================================
//  Component registration
// ============================================================================

using LoadBalancerRegistry =
    core::Registry<std::string, std::unique_ptr<ILoadBalancer>>;

static const core::Registrar<LoadBalancerRegistry, GreedyBalancer>
    _reg_greedy{LoadBalancerRegistry::instance(), "Greedy"};

} // namespace opencal::decomposition
