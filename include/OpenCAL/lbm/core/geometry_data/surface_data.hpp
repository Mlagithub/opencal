#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <array>

namespace opencal::lbm::core {

/**
 * @brief Representation of surface/boundary intersection details for curved boundaries.
 * 
 * Used for interpolated boundary conditions (e.g. Bouzidi) and observer-based calculations 
 * (like aerodynamic drag/lift integration).
 */
struct SurfaceData {
    Index boundary_id{0};                        // ID identifying the specific boundary surface
    real_t q{0.5};                               // Fractional distance to physical wall (0 < q <= 1.0)
    std::array<real_t, 3> normal{0.0, 0.0, 0.0};  // Wall normal vector pointing into the fluid
    real_t area_weight{1.0};                     // Area weight of the cell face on the boundary
};

} // namespace opencal::lbm::core
