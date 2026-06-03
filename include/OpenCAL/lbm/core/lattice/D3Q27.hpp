#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <array>

namespace opencal::lbm::core::lattice {

/**
 * @brief Descriptor for the standard 3D, 27-velocity (D3Q27) lattice model.
 */
struct D3Q27 {
    static constexpr int D = 3; // Dimensions
    static constexpr int Q = 27; // Number of discrete velocities
    
    // Speed of sound squared
    static constexpr real_t cs_sq = 1.0 / 3.0;

    // Discrete velocity directions (e_i)
    static constexpr std::array<int, Q> cx = {
         0,
         1, -1,  0,  0,  0,  0,
         1, -1,  1, -1,  1, -1,  1, -1,  0,  0,  0,  0,
         1, -1,  1, -1,  1, -1,  1, -1
    };
    static constexpr std::array<int, Q> cy = {
         0,
         0,  0,  1, -1,  0,  0,
         1,  1, -1, -1,  0,  0,  0,  0,  1, -1,  1, -1,
         1,  1, -1, -1,  1,  1, -1, -1
    };
    static constexpr std::array<int, Q> cz = {
         0,
         0,  0,  0,  0,  1, -1,
         0,  0,  0,  0,  1,  1, -1, -1,  1,  1, -1, -1,
         1,  1,  1,  1, -1, -1, -1, -1
    };

    // Equilibrium weights (w_i)
    static constexpr std::array<real_t, Q> w = {
        8.0 / 27.0,
        2.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,
        1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,
        1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,
        1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0,
        1.0 / 216.0, 1.0 / 216.0
    };

    // Opposite velocity indices (for bounce back boundaries)
    static constexpr std::array<int, Q> opp = {
        0,  // opp of 0 (0,0,0) is 0
        2,  // opp of 1 (1,0,0) is 2 (-1,0,0)
        1,  // opp of 2 (-1,0,0) is 1 (1,0,0)
        4,  // opp of 3 (0,1,0) is 4 (0,-1,0)
        3,  // opp of 4 (0,-1,0) is 3 (0,1,0)
        6,  // opp of 5 (0,0,1) is 6 (0,0,-1)
        5,  // opp of 6 (0,0,-1) is 5 (0,0,1)
        10, // opp of 7 (1,1,0) is 10 (-1,-1,0)
        9,  // opp of 8 (-1,1,0) is 9 (1,-1,0)
        8,  // opp of 9 (1,-1,0) is 8 (-1,1,0)
        7,  // opp of 10 (-1,-1,0) is 7 (1,1,0)
        14, // opp of 11 (1,0,1) is 14 (-1,0,-1)
        13, // opp of 12 (-1,0,1) is 13 (1,0,-1)
        12, // opp of 13 (1,0,-1) is 12 (-1,0,1)
        11, // opp of 14 (-1,0,-1) is 11 (1,0,1)
        18, // opp of 15 (0,1,1) is 18 (0,-1,-1)
        17, // opp of 16 (0,-1,1) is 17 (0,1,-1)
        16, // opp of 17 (0,1,-1) is 16 (0,-1,1)
        15, // opp of 18 (0,-1,-1) is 15 (0,1,1)
        26, // opp of 19 (1,1,1) is 26 (-1,-1,-1)
        25, // opp of 20 (-1,1,1) is 25 (1,-1,-1)
        24, // opp of 21 (1,-1,1) is 24 (-1,1,-1)
        23, // opp of 22 (-1,-1,1) is 23 (1,1,-1)
        22, // opp of 23 (1,1,-1) is 22 (-1,-1,1)
        21, // opp of 24 (-1,1,-1) is 21 (1,-1,1)
        20, // opp of 25 (1,-1,-1) is 20 (-1,1,1)
        19  // opp of 26 (-1,-1,-1) is 19 (1,1,1)
    };
};

} // namespace opencal::lbm::core::lattice
