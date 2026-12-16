// ============================================================================
//  block_forest.cpp — BlockForest method implementations
// ============================================================================
//
//  Stores the GlobalGrid PIMPL to keep grid_spec.hpp out of the main header,
//  preventing conflicts with gtest internals on MSVC.

#include <OpenCAL/domain/block_forest.hpp>
#include <OpenCAL/core/config.hpp>

namespace opencal::domain {

// ============================================================================
//  GlobalGrid PIMPL
// ============================================================================

struct BlockForest::GlobalGrid {
    ::opencal::GridSpec spec;
};

// ============================================================================
//  Constructors / destructor
// ============================================================================

BlockForest::BlockForest() : global_(std::make_unique<GlobalGrid>()) {}
BlockForest::~BlockForest() = default;
BlockForest::BlockForest(BlockForest&&) noexcept = default;
BlockForest& BlockForest::operator=(BlockForest&&) noexcept = default;

// ============================================================================
//  Global domain
// ============================================================================

void BlockForest::set_global_grid(const GridSpec& gs) {
    global_->spec = gs;
}

const GridSpec& BlockForest::global_grid() const {
    return global_->spec;
}

std::vector<core::Index> BlockForest::fluid_node_counts(
    const domain::FlagField& global_flags) const
{
    const GridSpec& g = global_->spec;
    std::vector<core::Index> counts;
    counts.reserve(blocks_.size());

    for (const auto& b : blocks_) {
        core::Index count = 0;
        for (core::Index iz = b->inner_z_begin(); iz < b->inner_z_end(); ++iz)
            for (core::Index iy = b->inner_y_begin(); iy < b->inner_y_end(); ++iy)
                for (core::Index ix = b->inner_x_begin(); ix < b->inner_x_end(); ++ix) {
                    int gx = 0, gy = 0, gz = 0;
                    b->local_to_global(
                        static_cast<int>(ix - b->inner_x_begin()),
                        static_cast<int>(iy - b->inner_y_begin()),
                        static_cast<int>(iz - b->inner_z_begin()), gx, gy, gz);
                    const core::Index gi =
                        static_cast<core::Index>(gx) +
                        g.Nx * (static_cast<core::Index>(gy) +
                                g.Ny * static_cast<core::Index>(gz));
                    if (global_flags.get_flag(gi) == NodeFlag::FLUID)
                        ++count;
                }
        counts.push_back(count);
    }
    return counts;
}

core::Index BlockForest::global_Nx() const { return global_->spec.Nx; }
core::Index BlockForest::global_Ny() const { return global_->spec.Ny; }
core::Index BlockForest::global_Nz() const { return global_->spec.Nz; }

bool BlockForest::global_per_x() const { return global_->spec.per_x; }
bool BlockForest::global_per_y() const { return global_->spec.per_y; }
bool BlockForest::global_per_z() const { return global_->spec.per_z; }

// ============================================================================
//  Spatial queries
// ============================================================================

BlockDomain* BlockForest::find_containing(int gi, int gj, int gk, int level) {
    for (auto& b : blocks_) {
        if (level != 0 && b->level() != level) continue;
        if (b->global_to_local(gi, gj, gk).has_value())
            return b.get();
    }
    return nullptr;
}

const BlockDomain* BlockForest::find_containing(int gi, int gj, int gk, int level) const {
    for (auto& b : blocks_) {
        if (level != 0 && b->level() != level) continue;
        if (b->global_to_local(gi, gj, gk).has_value())
            return b.get();
    }
    return nullptr;
}

// ============================================================================
//  Per-block offset
// ============================================================================

void BlockForest::set_global_offset(core::Index block_id,
                                     core::Index ox, core::Index oy, core::Index oz) {
    global_offsets_[block_id] = {ox, oy, oz};
    if (auto* b = get_block(block_id))
        b->set_global_offset(ox, oy, oz);
}

BlockForest::Offset BlockForest::global_offset(core::Index block_id) const {
    auto it = global_offsets_.find(block_id);
    return (it != global_offsets_.end()) ? it->second : Offset{};
}

} // namespace opencal::domain
