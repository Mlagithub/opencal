#pragma once

#include <array>
#include <cstddef>

namespace opencal::lbm::core::lattice::detail {

template <std::size_t Q>
constexpr int find_opposite(const std::array<int, Q>& cx, const std::array<int, Q>& cy,
                            int target_cx, int target_cy) {
    for (int j = 0; j < static_cast<int>(Q); ++j)
        if (cx[j] == target_cx && cy[j] == target_cy) return j;
    return -1;
}

template <std::size_t Q>
constexpr int find_opposite_3d(const std::array<int, Q>& cx, const std::array<int, Q>& cy,
                                const std::array<int, Q>& cz,
                                int target_cx, int target_cy, int target_cz) {
    for (int j = 0; j < static_cast<int>(Q); ++j)
        if (cx[j] == target_cx && cy[j] == target_cy && cz[j] == target_cz) return j;
    return -1;
}

} // namespace opencal::lbm::core::lattice::detail

/// Macro to generate the opp array from cx/cy(/cz) at compile time.
/// If any direction lacks an opposite, compilation fails with a constexpr error.
#define OPENCAL_MAKE_OPP(LatticeName, cx_arr, cy_arr)                              \
    static constexpr auto opp = []() {                                              \
        constexpr std::size_t Q = (cx_arr).size();                                  \
        std::array<int, Q> o{};                                                     \
        for (std::size_t i = 0; i < Q; ++i) {                                       \
            int found = ::opencal::lbm::core::lattice::detail::find_opposite<Q>(    \
                cx_arr, cy_arr, -cx_arr[i], -cy_arr[i]);                            \
            if (found < 0) throw "Lattice error: no opposite direction found";      \
            o[i] = found;                                                           \
        }                                                                           \
        return o;                                                                   \
    }();

#define OPENCAL_MAKE_OPP_3D(LatticeName, cx_arr, cy_arr, cz_arr)                    \
    static constexpr auto opp = []() {                                              \
        constexpr std::size_t Q = (cx_arr).size();                                  \
        std::array<int, Q> o{};                                                     \
        for (std::size_t i = 0; i < Q; ++i) {                                       \
            int found = ::opencal::lbm::core::lattice::detail::find_opposite_3d<Q>( \
                cx_arr, cy_arr, cz_arr, -cx_arr[i], -cy_arr[i], -cz_arr[i]);       \
            if (found < 0) throw "Lattice error: no opposite direction found";      \
            o[i] = found;                                                           \
        }                                                                           \
        return o;                                                                   \
    }();
