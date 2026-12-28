#pragma once

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/lattice/make_opp.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

#include <array>

namespace opencal::core::lattice
{

    struct D3Q27
    {
        static constexpr int D = 3;
        static constexpr int Q = 27;
        static constexpr real_t cs_sq = 1.0 / 3.0;

        static constexpr std::array<core::Vector<int, 3>, 27> c = {
            {{0, 0, 0},   {1, 0, 0},   {-1, 0, 0},  {0, 1, 0},  {0, -1, 0},  {0, 0, 1},
             {0, 0, -1},  {1, 1, 0},   {-1, 1, 0},  {1, -1, 0}, {-1, -1, 0}, {1, 0, 1},
             {-1, 0, 1},  {1, 0, -1},  {-1, 0, -1}, {0, 1, 1},  {0, -1, 1},  {0, 1, -1},
             {0, -1, -1}, {1, 1, 1},   {-1, 1, 1},  {1, -1, 1}, {-1, -1, 1}, {1, 1, -1},
             {-1, 1, -1}, {1, -1, -1}, {-1, -1, -1}}};

        static constexpr std::array<real_t, Q> w = {
            8.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,
            2.0 / 27.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,
            1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,
            1.0 / 54.0,  1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0,
            1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0};

        OPENCAL_MAKE_OPP(c)

        // ── GPU-compatible accessors (OPENCAL_HOST_DEV) ──
        static OPENCAL_HOST_DEV constexpr int c_at(int i, int d)
        {
            constexpr int vals[27][3] = {
                {0, 0, 0},   {1, 0, 0},   {-1, 0, 0},  {0, 1, 0},  {0, -1, 0},  {0, 0, 1},
                {0, 0, -1},  {1, 1, 0},   {-1, 1, 0},  {1, -1, 0}, {-1, -1, 0}, {1, 0, 1},
                {-1, 0, 1},  {1, 0, -1},  {-1, 0, -1}, {0, 1, 1},  {0, -1, 1},  {0, 1, -1},
                {0, -1, -1}, {1, 1, 1},   {-1, 1, 1},  {1, -1, 1}, {-1, -1, 1}, {1, 1, -1},
                {-1, 1, -1}, {1, -1, -1}, {-1, -1, -1}};
            return vals[i][d];
        }
        static OPENCAL_HOST_DEV constexpr core::real_t w_at(int i)
        {
            constexpr core::real_t vals[27] = {
                8.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,  2.0 / 27.0,
                2.0 / 27.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,
                1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,  1.0 / 54.0,
                1.0 / 54.0,  1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0,
                1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0};
            return vals[i];
        }
        static OPENCAL_HOST_DEV constexpr int opp_at(int i)
        {
            constexpr int vals[27] = {0,  2,  1,  4,  3,  6,  5,  10, 9,  8,  7,  14, 13, 12,
                                      11, 18, 17, 16, 15, 26, 25, 24, 23, 22, 21, 20, 19};
            return vals[i];
        }
    };

} // namespace opencal::core::lattice
