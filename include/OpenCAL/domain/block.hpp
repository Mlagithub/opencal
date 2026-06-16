#pragma once

#include <OpenCAL/core/types.hpp>
#include <array>
#include <cassert>

namespace opencal::domain {

class BlockDomain {
public:
    /// Uniform-halo constructor (backward compatible).
    BlockDomain(core::Index block_id, core::Index nx, core::Index ny, core::Index nz = 1,
                int halo_radius = 1)
        : block_id_(block_id), nx_(nx), ny_(ny), nz_(nz)
        , halo_x_(halo_radius), halo_y_(halo_radius), halo_z_(halo_radius) {}

    /// Per-dimension halo constructor — only add ghost layers in axes that
    /// are actually decomposed.  Non-decomposed axes get halo=0 so that
    /// inner_begin/end span the full local range.
    BlockDomain(core::Index block_id,
                core::Index nx, core::Index ny, core::Index nz,
                int hx, int hy, int hz)
        : block_id_(block_id), nx_(nx), ny_(ny), nz_(nz)
        , halo_x_(hx), halo_y_(hy), halo_z_(hz) {}

    // --- Grid dimensions ---
    core::Index block_id()   const { return block_id_; }
    core::Index nx()         const { return nx_; }
    core::Index ny()         const { return ny_; }
    core::Index nz()         const { return nz_; }
    core::Index total_nodes() const { return nx_ * ny_ * nz_; }

    // --- Ghost layer (per-axis) ---
    int halo_x() const { return halo_x_; }
    int halo_y() const { return halo_y_; }
    int halo_z() const { return halo_z_; }
    /// Uniform access: max across axes (backward compat).
    int halo_radius() const { return (halo_x_ > halo_y_ && halo_x_ > halo_z_) ? halo_x_ : (halo_y_ > halo_z_ ? halo_y_ : halo_z_); }

    /// Interior node ranges — halo on each side of the local grid.
    core::Index inner_x_begin() const { return halo_x_; }
    core::Index inner_x_end()   const { return nx_ - halo_x_; }
    core::Index inner_y_begin() const { return halo_y_; }
    core::Index inner_y_end()   const { return ny_ - halo_y_; }
    core::Index inner_z_begin() const { return halo_z_; }
    core::Index inner_z_end()   const { return nz_ - halo_z_; }

    core::Index num_inner_nodes() const {
        return (inner_x_end() - inner_x_begin())
             * (inner_y_end() - inner_y_begin())
             * (inner_z_end() - inner_z_begin());
    }

private:
    core::Index block_id_;
    core::Index nx_, ny_, nz_;
    int halo_x_, halo_y_, halo_z_;
};

} // namespace opencal::domain
