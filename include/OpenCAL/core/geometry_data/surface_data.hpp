#pragma once

#include <OpenCAL/core/types.hpp>
#include <array>

namespace opencal::lbm::core {

/**
 * @brief Per-link surface intersection data for curved boundaries.
 *
 * Produced by `preprocessing::LinkDetector` (cold path) and consumed by
 * `boundaries::wall::InterpolatedBB` (hot path) and force observers.
 *
 * This is the SINGLE data contract between preprocessing and boundaries —
 * neither side includes the other's headers (Constraint A/B).
 *
 * Fields used by InterpolatedBB: wall_idx, fluid_idx, direction, q, normal
 * Fields used by ForceCoefficients/MEM:  wall_idx, area_weight, normal
 */
struct SurfaceData {
    Index wall_idx{0};                             // Solid (curved-wall) node index
    Index fluid_idx{0};                            // Adjacent fluid node index
    int   direction{0};                            // Lattice direction from wall TO fluid
    real_t q{0.5};                                 // Fractional distance to wall (0 < q <= 1)
    std::array<real_t, 3> normal{0.0, 0.0, 0.0};   // Wall normal pointing into fluid
    real_t area_weight{1.0};                       // Face area weight (for force integration)
};

} // namespace opencal::lbm::core
