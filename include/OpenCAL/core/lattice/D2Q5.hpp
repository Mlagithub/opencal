#pragma once

#include <OpenCAL/core/types.hpp>
#include <array>

namespace opencal::lbm::core::lattice {

/**
 * @brief Descriptor for the 2D, 5-velocity (D2Q5) reduced lattice.
 *
 * Used for advection-diffusion equations (temperature, concentration)
 * in the passive-scalar LBM. D2Q5 contains only axis-aligned directions:
 *
 *   i=0: rest (0,0)
 *   i=1: East  (1,0)
 *   i=2: North (0,1)
 *   i=3: West  (-1,0)
 *   i=4: South (0,-1)
 *
 * Sound speed squared: cs² = 1/3 (consistent with D2Q9 for
 * proper coupling with the fluid solver via Boussinesq forcing).
 */
struct D2Q5 {
    static constexpr int D = 2;
    static constexpr int Q = 5;

    /// Speed of sound squared for thermal ADE-LBM.
    static constexpr real_t cs_sq = 1.0 / 3.0;

    /// Discrete velocity components (axis-aligned only).
    static constexpr std::array<int, Q> cx = { 0,  1,  0, -1,  0 };
    static constexpr std::array<int, Q> cy = { 0,  0,  1,  0, -1 };

    /// Equilibrium weights: w_rest = 1/3, w_axis = 1/6 each.
    static constexpr std::array<real_t, Q> w = {
        1.0 / 3.0,
        1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0
    };

    /// Opposite direction indices (for bounce-back).
    static constexpr std::array<int, Q> opp = {
        0,  // rest → rest
        3,  // E(1,0)  → W(-1,0)
        4,  // N(0,1)  → S(0,-1)
        1,  // W(-1,0) → E(1,0)
        2   // S(0,-1) → N(0,1)
    };
};

} // namespace opencal::lbm::core::lattice
