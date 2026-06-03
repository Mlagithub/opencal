#pragma once

#include <OpenCAL/lbm/core/types.hpp>

namespace opencal::lbm::dynamics {

/**
 * @brief Computes macroscopic density from distribution functions.
 * 
 * @tparam Lattice The lattice descriptor (e.g. D2Q9)
 * @tparam PdfAccessor A callable or object that returns f_i given direction i.
 * @param f The pdf accessor.
 * @return core::real_t Computed density rho.
 */
template <typename Lattice, typename PdfAccessor>
inline core::real_t compute_rho(const PdfAccessor& f) {
    core::real_t rho = 0.0;
    // Compile-time unrolled if the compiler sees Lattice::Q is small
    for (int i = 0; i < Lattice::Q; ++i) {
        rho += f(i);
    }
    return rho;
}

/**
 * @brief Computes macroscopic velocity (2D) from distribution functions.
 * 
 * @tparam Lattice The lattice descriptor.
 * @tparam PdfAccessor A callable or object that returns f_i given direction i.
 * @param f The pdf accessor.
 * @param rho The previously computed density.
 * @param ux Output for velocity X.
 * @param uy Output for velocity Y.
 */
template <typename Lattice, typename PdfAccessor>
inline void compute_velocity(const PdfAccessor& f, core::real_t rho, core::real_t& ux, core::real_t& uy) {
    core::real_t jx = 0.0;
    core::real_t jy = 0.0;
    
    for (int i = 0; i < Lattice::Q; ++i) {
        core::real_t fi = f(i);
        jx += fi * static_cast<core::real_t>(Lattice::cx[i]);
        jy += fi * static_cast<core::real_t>(Lattice::cy[i]);
    }
    
    core::real_t inv_rho = 1.0 / rho;
    ux = jx * inv_rho;
    uy = jy * inv_rho;
}

} // namespace opencal::lbm::dynamics
