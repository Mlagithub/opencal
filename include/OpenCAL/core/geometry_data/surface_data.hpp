#pragma once

#include <OpenCAL/core/types.hpp>

#include <array>
#include <cstdint>

namespace opencal::core
{

    /**
     * @brief Per-link surface intersection data for curved boundaries.
     *
     * Produced by `preprocessing::LinkDetector` (cold path) and consumed by
     * `boundaries::pdf::wall::InterpolatedBB` (hot path) and force observers.
     *
     * This is the SINGLE data contract between preprocessing and boundaries —
     * neither side includes the other's headers (Constraint A/B).
     *
     * Fields used by InterpolatedBB:  wall_idx, fluid_idx, direction, q, normal
     * Fields used by ForceCoefficients/MEM: wall_idx, area_weight, normal
     * Fields used by per-zone force output: zone_id
     *
     * @note The design document (§1, geometry_data/) describes 4 conceptual
     *       fields (q, normal, area_weight, boundary_id).  The actual struct
     *       uses wall_idx + fluid_idx + direction in place of a single
     *       boundary_id — this node-pair representation directly encodes the
     *       topology of the cut-link and eliminates a separate ID→node lookup
     *       in the hot path.
     */
    struct SurfaceData
    {
        Index wall_idx{0};  // Solid (curved-wall) node index
        Index fluid_idx{0}; // Adjacent fluid node index
        int direction{0};   // Lattice direction from wall TO fluid
        real_t q{0.5};      // Fractional distance from the FLUID node to the wall (0 < q <= 1)
        std::array<real_t, 3> normal{0.0, 0.0, 0.0}; // Wall normal pointing into fluid
        real_t area_weight{1.0};                     // Face area weight (for force integration)
        std::int16_t zone_id{0};                     // Zone/patch label used to group force output
    };

} // namespace opencal::core
