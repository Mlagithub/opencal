#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice/make_opp.hpp>
#include <array>

namespace opencal::lbm::core::lattice {

struct D2Q9 {
    static constexpr int D = 2;
    static constexpr int Q = 9;
    static constexpr real_t cs_sq = 1.0 / 3.0;

    static constexpr std::array<int, Q> cx = { 0,  1,  0, -1,  0,  1, -1, -1,  1 };
    static constexpr std::array<int, Q> cy = { 0,  0,  1,  0, -1,  1,  1, -1, -1 };

    static constexpr std::array<real_t, Q> w = {
        4.0 / 9.0,
        1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
    };

    OPENCAL_MAKE_OPP(D2Q9, cx, cy)
};

} // namespace opencal::lbm::core::lattice
