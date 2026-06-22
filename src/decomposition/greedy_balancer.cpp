// ============================================================================
//  greedy_balancer.cpp — Weight-descending greedy block-to-rank assignment
// ============================================================================

#include <OpenCAL/decomposition/load_balancer.hpp>
#include <OpenCAL/core/component_factory.hpp>

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

namespace opencal::decomposition {

// ============================================================================
//  Helper: count fluid nodes in a block
// ============================================================================

static core::Index count_fluid_nodes_in_block(
    const domain::BlockDomain& block,
    const domain::FlagField* flag_field)
{
    if (!flag_field) {
        // Every node counts — use inner volume
        return block.num_inner_nodes();
    }

    // Count only FLUID-tagged nodes within the block's interior
    core::Index count = 0;
    core::Index ix0 = block.inner_x_begin();
    core::Index ix1 = block.inner_x_end();
    core::Index iy0 = block.inner_y_begin();
    core::Index iy1 = block.inner_y_end();
    core::Index iz0 = block.inner_z_begin();
    core::Index iz1 = block.inner_z_end();

    for (core::Index iz = iz0; iz < iz1; ++iz)
        for (core::Index iy = iy0; iy < iy1; ++iy)
            for (core::Index ix = ix0; ix < ix1; ++ix) {
                core::Index idx = domain::BlockDomain::coord_to_index_static(
                    ix, iy, iz, block.nx(), block.ny());
                if (flag_field->get_flag(idx) == core::NodeFlag::FLUID)
                    ++count;
            }
    return count;
}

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
        core::Index w = count_fluid_nodes_in_block(*b, flag_field);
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

static const core::ComponentRegistrar<ILoadBalancer, GreedyBalancer>
    _reg_greedy{"Greedy"};

} // namespace opencal::decomposition
