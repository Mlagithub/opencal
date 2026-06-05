#pragma once

#include <OpenCAL/core/types.hpp>
#include <cassert>

namespace opencal::lbm::domain {

class BlockDomain {
public:
    BlockDomain(core::Index block_id, core::Index nx, core::Index ny, core::Index nz = 1,
                int halo_radius = 1)
        : block_id_(block_id), nx_(nx), ny_(ny), nz_(nz), halo_radius_(halo_radius) {}

    // --- Grid dimensions ---
    core::Index block_id() const { return block_id_; }
    core::Index nx() const { return nx_; }
    core::Index ny() const { return ny_; }
    core::Index nz() const { return nz_; }
    core::Index total_nodes() const { return nx_ * ny_ * nz_; }

    // --- Ghost layer ---
    int halo_radius() const { return halo_radius_; }
    int num_ghost_layers() const { return halo_radius_; }

    /// Index range of interior (non-ghost) nodes in x-direction: [halo_radius, nx - halo_radius)
    core::Index inner_x_begin() const { return halo_radius_; }
    core::Index inner_x_end()   const { return nx_ - halo_radius_; }
    core::Index inner_y_begin() const { return halo_radius_; }
    core::Index inner_y_end()   const { return ny_ - halo_radius_; }
    core::Index inner_z_begin() const { return halo_radius_; }
    core::Index inner_z_end()   const { return nz_ - halo_radius_; }

    /// Total number of interior nodes
    core::Index num_inner_nodes() const {
        return (inner_x_end() - inner_x_begin())
             * (inner_y_end() - inner_y_begin())
             * (inner_z_end() - inner_z_begin());
    }

private:
    core::Index block_id_;
    core::Index nx_, ny_, nz_;
    int halo_radius_;
};

} // namespace opencal::lbm::domain
