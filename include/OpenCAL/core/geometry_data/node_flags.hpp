#pragma once

#include <cstdint>

namespace opencal::core {

/**
 * @brief Represents the physical nature of a lattice node.
 *
 * Used during preprocessing and iteration. In the performance-critical hot
 * path, nodes are iterated via IndexLists rather than branching on NodeFlag.
 *
 * The enum values are deliberately contiguous starting from 0 so that
 * NodeFlag::COUNT can be used as a compile-time array size constant.
 * New types MUST be added before COUNT.
 */
enum class NodeFlag : uint8_t {
    // --- Fluid ---
    FLUID = 0,             ///< Bulk fluid node

    // --- Wall boundaries ---
    SOLID_BOUNCE_BACK = 1, ///< Solid node (no-slip, standard half-way bounce-back)
    MOVING_WALL = 2,       ///< Moving no-slip wall (momentum-augmented bounce-back)
    SOLID_CURVED = 3,      ///< Curved solid boundary (requires SurfaceData: q, normal)

    // --- Inlet / Outlet ---
    INLET_VELOCITY = 4,    ///< Velocity inlet (Dirichlet on u, density extrapolated)
    INLET_PRESSURE = 5,    ///< Pressure inlet/outlet (Dirichlet on ρ, velocity extrapolated)
    OUTLET = 6,            ///< Outflow boundary (Neumann / zero-gradient)

    // --- Symmetry / Periodic ---
    SYMMETRY = 7,          ///< Free-slip / symmetry plane (specular reflection)
    PERIODIC = 8,          ///< Periodic boundary (modulo indexing)

    // --- Sentinel ---
    /// Must be the last enumerator; defines the number of distinct flag types.
    COUNT
};

/// True for every wall-like flag that occupies the solid side of the domain.
/// Keeping the set in one place stops preprocessing, initial conditions and
/// cut-link detection from drifting apart.
inline constexpr bool is_solid(NodeFlag flag) noexcept
{
    return flag == NodeFlag::SOLID_BOUNCE_BACK ||
           flag == NodeFlag::MOVING_WALL ||
           flag == NodeFlag::SOLID_CURVED;
}

} // namespace opencal::core
