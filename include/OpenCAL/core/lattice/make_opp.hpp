#pragma once

#include <OpenCAL/core/math/vector.hpp>

#include <array>
#include <cstddef>

namespace opencal::core::lattice::detail
{

    /// Compute the opp (opposite direction) array from the unified velocity
    /// direction array `c`.  Returns opp[i] = j where c[j] == -c[i].
    /// Works for any D (2 or 3).  Constexpr — evaluated at compile time.
    template <std::size_t Q, int D>
    constexpr std::array<int, Q> compute_opp(const std::array<Vector<int, D>, Q> &c)
    {
        std::array<int, Q> o{};
        for (std::size_t i = 0; i < Q; ++i)
        {
            for (std::size_t j = 0; j < Q; ++j)
            {
                bool match = true;
                if constexpr (D >= 1)
                    if (c[j].data[0] != -c[i].data[0])
                    {
                        match = false;
                    }
                if constexpr (D >= 2)
                    if (match && c[j].data[1] != -c[i].data[1])
                    {
                        match = false;
                    }
                if constexpr (D >= 3)
                    if (match && c[j].data[2] != -c[i].data[2])
                    {
                        match = false;
                    }
                if (match)
                {
                    o[i] = static_cast<int>(j);
                    break;
                }
            }
        }
        return o;
    }

} // namespace opencal::core::lattice::detail

/// Generate the opp array.  Usage:  OPENCAL_MAKE_OPP(c)
#define OPENCAL_MAKE_OPP(c_arr)                                                                    \
    static constexpr auto opp = ::opencal::core::lattice::detail::compute_opp(c_arr);
