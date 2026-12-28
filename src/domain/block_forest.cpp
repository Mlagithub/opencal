// ============================================================================
//  block_forest.cpp — BlockForest method implementations
// ============================================================================
//
//  Stores the GlobalGrid PIMPL to keep grid_spec.hpp out of the main header,
//  preventing conflicts with gtest internals on MSVC.

#include <OpenCAL/domain/block_forest.hpp>

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

namespace opencal::domain
{

    // ============================================================================
    //  GlobalGrid PIMPL
    // ============================================================================

    struct BlockForest::GlobalGrid
    {
        ::opencal::GridSpec spec;
        std::unique_ptr<GridGeometry> geometry;
    };

    // ============================================================================
    //  Constructors / destructor
    // ============================================================================

    BlockForest::BlockForest() : global_(std::make_unique<GlobalGrid>())
    {
    }
    BlockForest::~BlockForest() = default;
    BlockForest::BlockForest(BlockForest &&) noexcept = default;
    BlockForest &BlockForest::operator=(BlockForest &&) noexcept = default;

    // ============================================================================
    //  Global domain
    // ============================================================================

    void BlockForest::set_global_grid(const GridSpec &gs)
    {
        global_->spec = gs;
        global_->geometry = std::make_unique<GridGeometry>(gs);
    }

    const GridSpec &BlockForest::global_grid() const
    {
        return global_->spec;
    }

    std::vector<core::Index> BlockForest::fluid_node_counts(
        const domain::FlagField &global_flags) const
    {
        const GridSpec &g = global_->spec;
        const GridGeometry global_grid(g);
        std::vector<core::Index> counts;
        counts.reserve(blocks_.size());

        for (const auto &b : blocks_)
        {
            core::Index count = 0;
            const BlockGeometry geometry(*b, global_grid);
            geometry.for_each_inner_cell(
                [&](const core::LatticeIndex &, const core::LatticeIndex &global_cell, core::Index)
                {
                    const core::Index gi = global_grid.flat_index(global_cell);
                    if (global_flags.get_flag(gi) == NodeFlag::FLUID)
                        ++count;
                });
            counts.push_back(count);
        }
        return counts;
    }

    core::Index BlockForest::global_Nx() const
    {
        return global_->spec.Nx;
    }
    core::Index BlockForest::global_Ny() const
    {
        return global_->spec.Ny;
    }
    core::Index BlockForest::global_Nz() const
    {
        return global_->spec.Nz;
    }

    bool BlockForest::global_per_x() const
    {
        return global_->spec.per_x;
    }
    bool BlockForest::global_per_y() const
    {
        return global_->spec.per_y;
    }
    bool BlockForest::global_per_z() const
    {
        return global_->spec.per_z;
    }

    // ============================================================================
    //  Spatial queries
    // ============================================================================

    BlockDomain *BlockForest::find_containing(int gi, int gj, int gk, int level)
    {
        return const_cast<BlockDomain *>(
            static_cast<const BlockForest *>(this)->find_containing(gi, gj, gk, level));
    }

    const BlockDomain *BlockForest::find_containing(int gi, int gj, int gk, int level) const
    {
        const core::LatticeIndex global_cell{gi, gj, gk};
        const std::unique_ptr<GridGeometry> fallback =
            global_->geometry ? nullptr : std::make_unique<GridGeometry>(global_->spec);
        const GridGeometry &global_geometry = global_->geometry ? *global_->geometry : *fallback;
        for (const auto &block : blocks_)
        {
            if (level != 0 && block->level() != level)
                continue;
            if (BlockGeometry(*block, global_geometry).owns_inner(global_cell))
                return block.get();
        }
        return nullptr;
    }

    // ============================================================================
    //  Per-block offset
    // ============================================================================

    void BlockForest::set_global_offset(core::Index block_id, core::Index ox, core::Index oy,
                                        core::Index oz)
    {
        global_offsets_[block_id] = {ox, oy, oz};
        if (auto *b = get_block(block_id))
            b->set_global_offset(ox, oy, oz);
    }

    BlockForest::Offset BlockForest::global_offset(core::Index block_id) const
    {
        auto it = global_offsets_.find(block_id);
        return (it != global_offsets_.end()) ? it->second : Offset{};
    }

} // namespace opencal::domain
