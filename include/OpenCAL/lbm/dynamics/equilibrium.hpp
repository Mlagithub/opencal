#pragma once

#include <OpenCAL/lbm/core/types.hpp>

namespace opencal::lbm::dynamics {

/**
 * @brief Computes the equilibrium distribution function (f^eq_i).
 * 
 * This uses the standard 2nd-order polynomial expansion of the Maxwell-Boltzmann distribution.
 * 
 * @tparam Lattice The lattice descriptor (e.g. D2Q9)
 * @param i The discrete velocity direction index.
 * @param rho Macroscopic density.
 * @param ux Macroscopic velocity X.
 * @param uy Macroscopic velocity Y.
 * @return core::real_t The equilibrium value for direction i.
 */
template <typename Lattice>
inline core::real_t compute_feq(int i, core::real_t rho, core::real_t ux, core::real_t uy) {
    core::real_t cu = static_cast<core::real_t>(Lattice::cx[i]) * ux + 
                      static_cast<core::real_t>(Lattice::cy[i]) * uy;
    core::real_t u_sq = ux * ux + uy * uy;
    
    core::real_t term1 = cu / Lattice::cs_sq;
    core::real_t term2 = (cu * cu) / (2.0 * Lattice::cs_sq * Lattice::cs_sq);
    core::real_t term3 = u_sq / (2.0 * Lattice::cs_sq);
    
    return Lattice::w[i] * rho * (1.0 + term1 + term2 - term3);
}

} // namespace opencal::lbm::dynamics
