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
    core::Vector<float, 3> domain_min{0, 0, 0};
    core::Vector<float, 3> dx{1, 1, 1};
    bool per_x = false, per_y = false, per_z = false;
    core::Index num_nodes() const { return Nx * Ny * Nz; }
};

} // namespace opencal
