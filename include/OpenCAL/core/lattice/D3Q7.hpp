#pragma once

#include <OpenCAL/core/types.hpp>
#include <array>

namespace opencal::lbm::core::lattice {

/**
 * @brief Descriptor for the 3D, 7-velocity (D3Q7) reduced lattice.
 *
 * Used for advection-diffusion equations in 3D. Contains only
 * axis-aligned directions:
 *
 *   i=0: rest   (0,0,0)
 *   i=1: East   (1,0,0)
 *   i=2: West   (-1,0,0)
 *   i=3: North  (0,1,0)
 *   i=4: South  (0,-1,0)
 *   i=5: Top    (0,0,1)
 *   i=6: Bottom (0,0,-1)
 *
 * Sound speed squared: cs² = 1/4 (standard for D3Q7).
 * Note: differs from D2Q5 (1/3) and D3Q19 (1/3) because only
 * axis-aligned directions contribute in D3Q7, and the standard
 * choice for thermal D3Q7 is cs² = 1/4.
 */
struct D3Q7 {
    static constexpr int D = 3;
    static constexpr int Q = 7;

    /// Speed of sound squared for thermal ADE-LBM in 3D.
    static constexpr real_t cs_sq = 1.0 / 4.0;

    /// Discrete velocity components (axis-aligned only).
    static constexpr std::array<int, Q> cx = { 0,  1, -1,  0,  0,  0,  0 };
    static constexpr std::array<int, Q> cy = { 0,  0,  0,  1, -1,  0,  0 };
    static constexpr std::array<int, Q> cz = { 0,  0,  0,  0,  0,  1, -1 };

    /// Equilibrium weights: w_rest = 1/4, w_axis = 1/8 each.
    static constexpr std::array<real_t, Q> w = {
        1.0 / 4.0,
        1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0
    };

    /// Opposite direction indices.
    static constexpr std::array<int, Q> opp = {
        0,  // rest → rest
        2,  // E(1,0,0)  → W(-1,0,0)
        1,  // W(-1,0,0) → E(1,0,0)
        4,  // N(0,1,0)  → S(0,-1,0)
        3,  // S(0,-1,0) → N(0,1,0)
        6,  // T(0,0,1)  → B(0,0,-1)
        5   // B(0,0,-1) → T(0,0,1)
    };
};

} // namespace opencal::lbm::core::lattice
