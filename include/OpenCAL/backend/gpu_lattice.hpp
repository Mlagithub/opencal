#pragma once
// ============================================================================
//  gpu_lattice.hpp — Device-compatible constexpr lattice accessors
// ============================================================================
//
//  nvcc with --expt-relaxed-constexpr supports constexpr *functions* on device
//  but not constexpr *variables* with complex types (e.g., std::array<Vector>).
//  This header provides constexpr accessor *functions* that return individual
//  lattice values (c[i][d], w[i], opp[i]) without intermediate data structures.

#include <OpenCAL/core/types.hpp>

namespace opencal::backend::gpu {

// ============================================================================
//  D2Q9
// ============================================================================

inline constexpr int d2q9_cx(int i) {
    constexpr int v[9] = { 0, 1, 0,-1, 0, 1,-1,-1, 1};
    return v[i];
}
inline constexpr int d2q9_cy(int i) {
    constexpr int v[9] = { 0, 0, 1, 0,-1, 1, 1,-1,-1};
    return v[i];
}
inline constexpr int d2q9_opp(int i) {
    constexpr int v[9] = {0,3,4,1,2,7,8,5,6};
    return v[i];
}
inline constexpr core::real_t d2q9_w(int i) {
    constexpr core::real_t v[9] = {
        4.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0,
        1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0
    };
    return v[i];
}

// ============================================================================
//  D3Q19
// ============================================================================

inline constexpr int d3q19_cx(int i) {
    constexpr int v[19] = {0,1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1,0,0,0,0};
    return v[i];
}
inline constexpr int d3q19_cy(int i) {
    constexpr int v[19] = {0,0,0,1,-1,0,0,1,-1,-1,1,0,0,0,0,1,-1,1,-1};
    return v[i];
}
inline constexpr int d3q19_cz(int i) {
    constexpr int v[19] = {0,0,0,0,0,1,-1,0,0,0,0,1,-1,-1,1,1,-1,-1,1};
    return v[i];
}
inline constexpr int d3q19_opp(int i) {
    constexpr int v[19] = {0,3,4,1,2,7,8,5,6,11,12,9,10,15,16,13,14,17,18};
    return v[i];
}
inline constexpr core::real_t d3q19_w(int i) {
    constexpr core::real_t v[19] = {
        1.0/3.0,
        1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0,
        1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0,
        1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0
    };
    return v[i];
}

// ============================================================================
//  D3Q27
// ============================================================================

inline constexpr int d3q27_cx(int i) {
    constexpr int v[27] = {0,1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1,0,0,0,0,1,1,-1,-1,1,1,-1,-1};
    return v[i];
}
inline constexpr int d3q27_cy(int i) {
    constexpr int v[27] = {0,0,0,1,-1,0,0,1,-1,-1,1,0,0,0,0,1,-1,1,-1,1,1,1,1,-1,-1,-1,-1};
    return v[i];
}
inline constexpr int d3q27_cz(int i) {
    constexpr int v[27] = {0,0,0,0,0,1,-1,0,0,0,0,1,-1,-1,1,1,-1,-1,1,1,-1,1,-1,1,-1,1,-1};
    return v[i];
}
inline constexpr int d3q27_opp(int i) {
    constexpr int v[27] = {0,3,4,1,2,7,8,5,6,11,12,9,10,15,16,13,14,17,18,24,25,26,21,22,23,19,20};
    return v[i];
}
inline constexpr core::real_t d3q27_w(int i) {
    constexpr core::real_t v[27] = {
        8.0/27.0,
        2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0, 2.0/27.0,
        1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0,
        1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0, 1.0/54.0,
        1.0/216.0, 1.0/216.0, 1.0/216.0, 1.0/216.0, 1.0/216.0, 1.0/216.0,
        1.0/216.0, 1.0/216.0
    };
    return v[i];
}

// ============================================================================
//  Type-dispatched helpers (call from CUDA kernels)
// ============================================================================

template <typename Lattice>
inline constexpr int lattice_cx(int i) {
    if constexpr (Lattice::Q == 9)  return d2q9_cx(i);
    if constexpr (Lattice::Q == 19) return d3q19_cx(i);
    if constexpr (Lattice::Q == 27) return d3q27_cx(i);
    return 0;
}
template <typename Lattice>
inline constexpr int lattice_cy(int i) {
    if constexpr (Lattice::Q == 9)  return d2q9_cy(i);
    if constexpr (Lattice::Q == 19) return d3q19_cy(i);
    if constexpr (Lattice::Q == 27) return d3q27_cy(i);
    return 0;
}
template <typename Lattice>
inline constexpr int lattice_cz(int i) {
    if constexpr (Lattice::D >= 3) {
        if constexpr (Lattice::Q == 19) return d3q19_cz(i);
        if constexpr (Lattice::Q == 27) return d3q27_cz(i);
    }
    return 0;
}
template <typename Lattice>
inline constexpr int lattice_opp(int i) {
    if constexpr (Lattice::Q == 9)  return d2q9_opp(i);
    if constexpr (Lattice::Q == 19) return d3q19_opp(i);
    if constexpr (Lattice::Q == 27) return d3q27_opp(i);
    return 0;
}
template <typename Lattice>
inline constexpr core::real_t lattice_w(int i) {
    if constexpr (Lattice::Q == 9)  return d2q9_w(i);
    if constexpr (Lattice::Q == 19) return d3q19_w(i);
    if constexpr (Lattice::Q == 27) return d3q27_w(i);
    return 0;
}

// ============================================================================
//  Helper: returns Lattice::c(i, d) as a plain int (C++-legal, device-safe)
// ============================================================================

template <typename Lattice>
inline constexpr int lattice_c(int i, int d) {
    if (d == 0) return lattice_cx<Lattice>(i);
    if (d == 1) return lattice_cy<Lattice>(i);
    return lattice_cz<Lattice>(i);
}

} // namespace opencal::backend::gpu
