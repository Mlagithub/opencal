#pragma once

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/lattice/make_opp.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

#include <array>

namespace opencal::core::lattice
{

    struct D3Q7
    {
        static constexpr int D = 3;
        static constexpr int Q = 7;
        static constexpr real_t cs_sq = 1.0 / 4.0;

        static constexpr std::array<core::Vector<int, 3>, 7> c = {
            {{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};

        static constexpr std::array<real_t, Q> w = {1.0 / 4.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0,
                                                    1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0};

        OPENCAL_MAKE_OPP(c)

        // ── GPU-compatible accessors (OPENCAL_HOST_DEV) ──
        static OPENCAL_HOST_DEV constexpr int c_at(int i, int d)
        {
            constexpr int vals[7][3] = {{0, 0, 0},  {1, 0, 0}, {-1, 0, 0}, {0, 1, 0},
                                        {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
            return vals[i][d];
        }
        static OPENCAL_HOST_DEV constexpr core::real_t w_at(int i)
        {
            constexpr core::real_t vals[7] = {1.0 / 4.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0,
                                              1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0};
            return vals[i];
        }
        static OPENCAL_HOST_DEV constexpr int opp_at(int i)
        {
            constexpr int vals[7] = {0, 2, 1, 4, 3, 6, 5};
            return vals[i];
        }
    };

} // namespace opencal::core::lattice
