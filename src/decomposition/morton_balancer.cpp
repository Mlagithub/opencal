// ============================================================================
//  morton_balancer.cpp — Morton Z-order contiguous-slice assignment
// ============================================================================

#include <OpenCAL/decomposition/load_balancer.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/component_factory.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace opencal::decomposition {

// ============================================================================
//  Morton encoding (21 bits per axis -> 63-bit key)
// ============================================================================
//  This is the same algorithm used by CacheBlockMapper::morton3().

static std::uint64_t expand_bits(std::uint64_t v)
{
    v = (v | (v << 32)) & 0x7fff00000000FFFFULL;
    v = (v | (v << 16)) & 0x00ff0000ff0000ffULL;
    v = (v | (v <<  8)) & 0xf00f00f00f00f00fULL;
    v = (v | (v <<  4)) & 0xc30c30c30c30c30cULL;
    v = (v | (v <<  2)) & 0x9249249249249249ULL;
    return v;
}

static std::uint64_t morton3(std::uint64_t x, std::uint64_t y, std::uint64_t z)
{
    return expand_bits(x) | (expand_bits(y) << 1) | (expand_bits(z) << 2);
}

// ============================================================================
//  Fluid-node counting helper
// ============================================================================

static core::Index count_fluid_nodes_in_block(
    const domain::BlockDomain& block,
    const domain::FlagField* flag_field)
{
    if (!flag_field)
        return block.num_inner_nodes();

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
//  MortonBalancer::assign
// ============================================================================

std::vector<std::vector<core::Index>> MortonBalancer::assign(
    const domain::BlockForest& forest,
    int mpi_size,
    const domain::FlagField* flag_field) const
{
    const auto& blocks = forest.blocks();
    const std::size_t N = blocks.size();

    // 1. Compute Morton key + weight per block.
    //    We use the block's INNER CENTROID (midpoint of interior nodes) as
    //    the spatial coordinate — this correctly distinguishes blocks of
    //    different sizes that share the same origin (AMR).  For uniform
    //    decompositions origin and centroid produce identical ordering.
    struct Entry {
        core::Index   id;
        std::uint64_t key;
        core::Index   weight;
    };
    std::vector<Entry> entries;
    entries.reserve(N);

    // Determine global domain extent (in terms of inner-grid coordinate space)
    // for normalisation to [0, 2^20).
    core::Index global_max_x = 0, global_max_y = 0, global_max_z = 0;
    for (auto& b : blocks) {
        auto off = forest.global_offset(b->block_id());
        // Bbox end of inner nodes (exclusive upper bound)
        core::Index bx_end = off.x + (b->inner_x_end() - b->inner_x_begin());
        core::Index by_end = off.y + (b->inner_y_end() - b->inner_y_begin());
        core::Index bz_end = off.z + (b->inner_z_end() - b->inner_z_begin());
        if (bx_end > global_max_x) global_max_x = bx_end;
        if (by_end > global_max_y) global_max_y = by_end;
        if (bz_end > global_max_z) global_max_z = bz_end;
    }
    if (global_max_x == 0) global_max_x = 1;
    if (global_max_y == 0) global_max_y = 1;
    if (global_max_z == 0) global_max_z = 1;

    for (auto& b : blocks) {
        Entry e;
        e.id     = b->block_id();
        e.weight = count_fluid_nodes_in_block(*b, flag_field);

        auto off = forest.global_offset(b->block_id());
        // Use the inner-centroid coordinates for Morton encoding.
        // For uniform blocks this is equivalent to using the origin, but
        // for non-uniform / AMR blocks the centroid better distinguishes
        // blocks of different sizes that share a corner.
        core::Index cx = off.x + (b->inner_x_end() - b->inner_x_begin()) / 2;
        core::Index cy = off.y + (b->inner_y_end() - b->inner_y_begin()) / 2;
        core::Index cz = off.z + (b->inner_z_end() - b->inner_z_begin()) / 2;

        // Normalise to [0, 2^20) for Morton.
        std::uint64_t mx = static_cast<std::uint64_t>(
            cx * ((1ULL << 20) - 1) / global_max_x);
        std::uint64_t my = static_cast<std::uint64_t>(
            cy * ((1ULL << 20) - 1) / global_max_y);
        std::uint64_t mz = static_cast<std::uint64_t>(
            cz * ((1ULL << 20) - 1) / global_max_z);
        e.key = morton3(mx, my, mz);

        entries.push_back(e);
    }

    // 2. Sort by Morton key -> spatial locality
    std::sort(entries.begin(), entries.end(),
              [](const Entry& a, const Entry& b) { return a.key < b.key; });

    // 3. Compute total weight and target per rank
    core::Index total_weight = 0;
    for (auto& e : entries) total_weight += e.weight;
    core::Index target = (total_weight + mpi_size - 1) / mpi_size;

    // 4. Contiguous slicing along the Morton curve
    std::vector<std::vector<core::Index>> rank_blocks(
        static_cast<std::size_t>(mpi_size));
    core::Index accum = 0;
    std::size_t  rank = 0;

    for (auto& e : entries) {
        if (rank + 1 < static_cast<std::size_t>(mpi_size) &&
            accum + e.weight > target && accum > 0) {
            ++rank;
            accum = 0;
        }
        rank_blocks[rank].push_back(e.id);
        accum += e.weight;
    }

    OPENCAL_DEBUG("MortonBalancer: ", N, " blocks -> ", mpi_size, " ranks");
    return rank_blocks;
}

// ============================================================================
//  Component registration
// ============================================================================

static const core::ComponentRegistrar<ILoadBalancer, MortonBalancer>
    _reg_morton{"Morton"};

} // namespace opencal::decomposition
