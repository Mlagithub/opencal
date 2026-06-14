#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/lattice/make_opp.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <array>

namespace opencal::core::lattice {

struct D3Q27 {
    static constexpr int D = 3;
    static constexpr int Q = 27;
    static constexpr real_t cs_sq = 1.0 / 3.0;

    static constexpr std::array<core::Vector<int, 3>, 27> c = {{
        { 0, 0, 0}, { 1, 0, 0}, {-1, 0, 0}, { 0, 1, 0}, { 0,-1, 0}, { 0, 0, 1}, { 0, 0,-1},
        { 1, 1, 0}, {-1, 1, 0}, { 1,-1, 0}, {-1,-1, 0},
        { 1, 0, 1}, {-1, 0, 1}, { 1, 0,-1}, {-1, 0,-1},
        { 0, 1, 1}, { 0,-1, 1}, { 0, 1,-1}, { 0,-1,-1},
        { 1, 1, 1}, {-1, 1, 1}, { 1,-1, 1}, {-1,-1, 1},
        { 1, 1,-1}, {-1, 1,-1}, { 1,-1,-1}, {-1,-1,-1}
    }};

    static constexpr std::array<real_t, Q> w = {
        8.0/27.0,
        2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0,
        1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0,
        1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0,
        1.0/216.0, 1.0/216.0, 1.0/216.0, 1.0/216.0,
        1.0/216.0, 1.0/216.0, 1.0/216.0, 1.0/216.0
    };

    OPENCAL_MAKE_OPP(c)

    // ── GPU-compatible accessors (OPENCAL_HOST_DEV) ──
    static OPENCAL_HOST_DEV constexpr int c_at(int i, int d) {
        constexpr int vals[27][3] = {
            { 0, 0, 0}, { 1, 0, 0}, {-1, 0, 0}, { 0, 1, 0}, { 0,-1, 0}, { 0, 0, 1}, { 0, 0,-1},
            { 1, 1, 0}, {-1, 1, 0}, { 1,-1, 0}, {-1,-1, 0},
            { 1, 0, 1}, {-1, 0, 1}, { 1, 0,-1}, {-1, 0,-1},
            { 0, 1, 1}, { 0,-1, 1}, { 0, 1,-1}, { 0,-1,-1},
            { 1, 1, 1}, {-1, 1, 1}, { 1,-1, 1}, {-1,-1, 1},
            { 1, 1,-1}, {-1, 1,-1}, { 1,-1,-1}, {-1,-1,-1}
        };
        return vals[i][d];
    }
    static OPENCAL_HOST_DEV constexpr core::real_t w_at(int i) {
        constexpr core::real_t vals[27] = {
            8.0/27.0,
            2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0,
            1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0,
            1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0,
            1.0/216.0, 1.0/216.0, 1.0/216.0, 1.0/216.0,
            1.0/216.0, 1.0/216.0, 1.0/216.0, 1.0/216.0
        };
        return vals[i];
    }
    static OPENCAL_HOST_DEV constexpr int opp_at(int i) {
        constexpr int vals[27] = {0, 3, 4, 1, 2, 7, 8, 5, 6, 11, 12, 9, 10, 15, 16, 13, 14, 17, 18, 24, 25, 26, 21, 22, 23, 19, 20};
        return vals[i];
    }
};

} // namespace opencal::core::lattice
