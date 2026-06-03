#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <OpenCAL/lbm/core/math/vector.hpp>

namespace opencal::lbm::dynamics {

/**
 * @brief Computes the equilibrium distribution function (f^eq_i) for generic dimensions.
 * 
 * Uses the standard 2nd-order polynomial expansion.
 * 
 * @tparam Lattice The lattice descriptor (e.g. D2Q9, D3Q19, D3Q27)
 * @param i The discrete velocity direction index.
 * @param rho Macroscopic density.
 * @param u Macroscopic velocity vector.
 * @return core::real_t The equilibrium value for direction i.
 */
template <typename Lattice>
inline core::real_t compute_feq(int i, core::real_t rho, const core::Vector<core::real_t, Lattice::D>& u) {
    core::real_t cu = static_cast<core::real_t>(Lattice::cx[i]) * u[0] +
                      static_cast<core::real_t>(Lattice::cy[i]) * u[1];
    
    if constexpr (Lattice::D >= 3) {
        cu += static_cast<core::real_t>(Lattice::cz[i]) * u[2];
    }
    
    core::real_t u_sq = 0.0;
    for (int d = 0; d < Lattice::D; ++d) {
        u_sq += u[d] * u[d];
    }
    
    core::real_t term1 = cu / Lattice::cs_sq;
    core::real_t term2 = (cu * cu) / (2.0 * Lattice::cs_sq * Lattice::cs_sq);
    core::real_t term3 = u_sq / (2.0 * Lattice::cs_sq);
    
    return Lattice::w[i] * rho * (1.0 + term1 + term2 - term3);
}

} // namespace opencal::lbm::dynamics
