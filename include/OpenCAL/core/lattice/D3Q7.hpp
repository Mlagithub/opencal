#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice/make_opp.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <array>

namespace opencal::core::lattice {

struct D3Q7 {
    static constexpr int D = 3;
    static constexpr int Q = 7;
    static constexpr real_t cs_sq = 1.0 / 4.0;

    static constexpr std::array<core::Vector<int, 3>, 7> c = {{
        { 0, 0, 0}, { 1, 0, 0}, {-1, 0, 0}, { 0, 1, 0}, { 0,-1, 0}, { 0, 0, 1}, { 0, 0,-1}
    }};

    static constexpr std::array<real_t, Q> w = {
        1.0 / 4.0,
        1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0
    };

    OPENCAL_MAKE_OPP(c)
};

} // namespace opencal::core::lattice
