#pragma once
// ============================================================================
//  device_feq.hpp — OPENCAL_HOST_DEV equilibrium helper
// ============================================================================
//
//  Uses Lattice::c_at(i, d) and Lattice::w_at(i) which are device-compatible.
//  Shared by all relaxation operator headers.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice/lattice_macros.hpp>

namespace opencal::dynamics::relaxation {

template <typename Lattice>
OPENCAL_HOST_DEV inline core::real_t device_feq(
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

} // namespace opencal::dynamics::relaxation
