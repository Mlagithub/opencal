#pragma once

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/lattice/make_opp.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

#include <array>

namespace opencal::core::lattice
{

    struct D2Q5
    {
        static constexpr int D = 2;
        static constexpr int Q = 5;
        static constexpr real_t cs_sq = 1.0 / 3.0;

        static constexpr std::array<core::Vector<int, 2>, 5> c = {
            {{0, 0}, {1, 0}, {0, 1}, {-1, 0}, {0, -1}}};

        static constexpr std::array<real_t, Q> w = {1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0,
                                                    1.0 / 6.0};

        OPENCAL_MAKE_OPP(c)

        // ── GPU-compatible accessors (OPENCAL_HOST_DEV) ──
        static OPENCAL_HOST_DEV constexpr int c_at(int i, int d)
        {
            constexpr int vals[5][2] = {{0, 0}, {1, 0}, {0, 1}, {-1, 0}, {0, -1}};
            return vals[i][d];
        }
        static OPENCAL_HOST_DEV constexpr core::real_t w_at(int i)
        {
            constexpr core::real_t vals[5] = {1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0,
                                              1.0 / 6.0};
            return vals[i];
        }
        static OPENCAL_HOST_DEV constexpr int opp_at(int i)
        {
            constexpr int vals[5] = {0, 3, 4, 1, 2};
            return vals[i];
        }
    };

} // namespace opencal::core::lattice
