#pragma once

#include <array>
#include <cstddef>

namespace opencal::lbm::core::lattice::detail {

/// constexpr helper: find the direction index whose velocity equals (-cx, -cy, -cz).
/// Fails at compile time if no opposite direction is found.
template <std::size_t Q>
constexpr int find_opposite(const int (&cx)[Q], const int (&cy)[Q],
                            int target_cx, int target_cy) {
    for (int j = 0; j < static_cast<int>(Q); ++j) {
        if (cx[j] == target_cx && cy[j] == target_cy) return j;
    }
    // Compile-time error: no opposite found
    return -1; // triggers static_assert below
}

template <std::size_t Q>
constexpr int find_opposite_3d(const int (&cx)[Q], const int (&cy)[Q],
                                const int (&cz)[Q],
                                int target_cx, int target_cy, int target_cz) {
    for (int j = 0; j < static_cast<int>(Q); ++j) {
        if (cx[j] == target_cx && cy[j] == target_cy && cz[j] == target_cz) return j;
    }
    return -1;
}

} // namespace opencal::lbm::core::lattice::detail

/// Macro to generate the opp array from cx/cy(/cz) arrays at compile time.
/// Usage: OPENCAL_MAKE_OPP(D2Q9, cx, cy)
///        OPENCAL_MAKE_OPP_3D(D3Q19, cx, cy, cz)
#define OPENCAL_MAKE_OPP(LatticeName, cx_arr, cy_arr)                              \
    static constexpr auto opp = []() {                                              \
        constexpr int Q = sizeof(cx_arr) / sizeof(cx_arr[0]);                       \
        std::array<int, Q> o{};                                                     \
        for (int i = 0; i < Q; ++i) {                                               \
            int found = ::opencal::lbm::core::lattice::detail::find_opposite<Q>(    \
                cx_arr, cy_arr, -cx_arr[i], -cy_arr[i]);                            \
            static_assert(found >= 0, "Lattice opp: no opposite direction found");  \
            o[i] = found;                                                           \
        }                                                                           \
        return o;                                                                   \
    }()

#define OPENCAL_MAKE_OPP_3D(LatticeName, cx_arr, cy_arr, cz_arr)                    \
    static constexpr auto opp = []() {                                              \
        constexpr int Q = sizeof(cx_arr) / sizeof(cx_arr[0]);                       \
        std::array<int, Q> o{};                                                     \
        for (int i = 0; i < Q; ++i) {                                               \
            int found = ::opencal::lbm::core::lattice::detail::find_opposite_3d<Q>( \
                cx_arr, cy_arr, cz_arr, -cx_arr[i], -cy_arr[i], -cz_arr[i]);       \
            static_assert(found >= 0, "Lattice opp: no opposite direction found");  \
            o[i] = found;                                                           \
        }                                                                           \
        return o;                                                                   \
    }()
