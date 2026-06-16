#pragma once
// ============================================================================
//  equilibrium.hpp — OPENCAL_HOST_DEV equilibrium distribution function
// ============================================================================
//
//  Phase 1: Unified compute_feq works on both CPU and GPU.
//  Primary signature takes raw C array `const real_t u[]` for device compat.
//  Vector overload delegates to raw-array version for CPU convenience.
//
//  Uses Lattice::c_at(i, d) and Lattice::w_at(i) which are OPENCAL_HOST_DEV
//  constexpr accessors — compatible with both host and device compilation.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/lattice/lattice_macros.hpp>

namespace opencal::dynamics {

/**
 * @brief Computes the equilibrium distribution function (f^eq_i) for generic dimensions.
 *
 * Uses the standard 2nd-order polynomial expansion.
 * Primary signature: raw C array for OPENCAL_HOST_DEV compatibility.
 *
 * @tparam Lattice The lattice descriptor (e.g. D2Q9, D3Q19, D3Q27)
 * @param i The discrete velocity direction index.
 * @param rho Macroscopic density.
 * @param u Macroscopic velocity as raw array (device-compatible).
 * @return core::real_t The equilibrium value for direction i.
 */
template <typename Lattice>
OPENCAL_HOST_DEV inline core::real_t compute_feq(
    int i, core::real_t rho, const core::real_t u[])
{
    core::real_t cu = 0;
    core::real_t u2 = 0;
    constexpr int D = Lattice::D;
    #pragma unroll
    for (int d = 0; d < D; ++d) {
        core::real_t ud = u[d];
        cu += static_cast<core::real_t>(Lattice::c_at(i, d)) * ud;
        u2 += ud * ud;
    }
    core::real_t w = Lattice::w_at(i);
    core::real_t cs2 = Lattice::cs_sq;
    return rho * w * (core::real_t(1.0) + cu / cs2
                      + core::real_t(0.5) * (cu * cu) / (cs2 * cs2)
                      - core::real_t(0.5) * u2 / cs2);
}

/**
 * @brief Vector overload — delegates to raw-array version for CPU convenience.
 *
 * Kept host-only (no OPENCAL_HOST_DEV) because Vector::data_ptr() is not
 * marked for device use.  GPU code calls the raw-array overload directly.
 */
template <typename Lattice>
inline core::real_t compute_feq(int i, core::real_t rho,
                                const core::Vector<core::real_t, Lattice::D>& u)
{
    return compute_feq<Lattice>(i, rho, u.data_ptr());
}

} // namespace opencal::dynamics
