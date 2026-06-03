#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <array>

namespace opencal::lbm::core::lattice {

/**
 * @brief Descriptor for the standard 2D, 9-velocity (D2Q9) lattice model.
 *
 * It provides compile-time constants for weights, discrete velocities, 
 * and opposite directions (for bounce-back), allowing the compiler to 
 * optimize inner loops heavily without loading these from memory.
 */
struct D2Q9 {
    static constexpr int D = 2; // Dimensions
    static constexpr int Q = 9; // Number of discrete velocities
    
    // Speed of sound squared
    static constexpr real_t cs_sq = 1.0 / 3.0;

    // Discrete velocity directions (e_i)
    static constexpr std::array<int, Q> cx = { 0,  1,  0, -1,  0,  1, -1, -1,  1 };
    static constexpr std::array<int, Q> cy = { 0,  0,  1,  0, -1,  1,  1, -1, -1 };

    // Equilibrium weights (w_i)
    static constexpr std::array<real_t, Q> w = {
        4.0 / 9.0,
        1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
    };

    // Opposite velocity indices (for bounce back boundaries)
    // opp[i] returns the index of the velocity pointing in the reverse direction of i
    static constexpr std::array<int, Q> opp = {
        0, // opp of 0 (0,0) is 0
        3, // opp of 1 (1,0) is 3 (-1,0)
        4, // opp of 2 (0,1) is 4 (0,-1)
        1, // opp of 3 (-1,0) is 1 (1,0)
        2, // opp of 4 (0,-1) is 2 (0,1)
        7, // opp of 5 (1,1) is 7 (-1,-1)
        8, // opp of 6 (-1,1) is 8 (1,-1)
        5, // opp of 7 (-1,-1) is 5 (1,1)
        6  // opp of 8 (1,-1) is 6 (-1,1)
    };
};

} // namespace opencal::lbm::core::lattice
