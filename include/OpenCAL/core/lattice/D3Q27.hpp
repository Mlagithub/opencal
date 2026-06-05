#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice/make_opp.hpp>
#include <array>

namespace opencal::lbm::core::lattice {

struct D3Q27 {
    static constexpr int D = 3;
    static constexpr int Q = 27;
    static constexpr real_t cs_sq = 1.0 / 3.0;

    static constexpr std::array<int, Q> cx = { 0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1 };
    static constexpr std::array<int, Q> cy = { 0, 0, 0, 1,-1, 0, 0, 1, 1,-1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1, 1,-1,-1, 1, 1,-1,-1 };
    static constexpr std::array<int, Q> cz = { 0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1, 1, 1, 1, 1,-1,-1,-1,-1 };

    static constexpr std::array<real_t, Q> w = {
        8.0/27.0,
        2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0,
        1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0,
        1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0,
        1.0/216.0, 1.0/216.0, 1.0/216.0, 1.0/216.0,
        1.0/216.0, 1.0/216.0, 1.0/216.0, 1.0/216.0
    };

    OPENCAL_MAKE_OPP_3D(D3Q27, cx, cy, cz)
};

} // namespace opencal::lbm::core::lattice
