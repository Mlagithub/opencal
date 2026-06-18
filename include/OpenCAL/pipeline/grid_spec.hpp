#pragma once
// ============================================================================
//  grid_spec.hpp — GridSpec data structure
// ============================================================================
//  Extracted from simulation.hpp.  Used by preprocessing/grid_from_zones.hpp
//  and SimulationSpec without pulling in the full simulation pipeline.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>

namespace opencal {

struct GridSpec {
    core::Index Nx = 0, Ny = 0, Nz = 1;
    core::Vector<core::real_t, 3> domain_min{0, 0, 0};
    core::Vector<core::real_t, 3> dx{1, 1, 1};
    bool per_x = false, per_y = false, per_z = false;

    /// Number of physical nodes.
    core::Index num_nodes() const { return Nx * Ny * Nz; }

    // ── Extended (allocated) dimensions — include physical ghost layers ──
    // Currently return physical dimensions; will add +2 per periodic
    // direction when ghost layers are enabled.

    core::Index alloc_Nx() const { return Nx; }
    core::Index alloc_Ny() const { return Ny; }
    core::Index alloc_Nz() const { return Nz; }
    core::Index alloc_num_nodes() const { return num_nodes(); }

    /// Ghost-layer offset: physical coord → memory coord translation.
    int ghost_offset_x() const { return 0; }
    int ghost_offset_y() const { return 0; }
    int ghost_offset_z() const { return 0; }

    /// True when mem_idx belongs to a physical ghost layer.
    bool is_ghost(core::Index /*mem_idx*/) const { return false; }
};

} // namespace opencal
