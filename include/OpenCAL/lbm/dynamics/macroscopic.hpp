#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <OpenCAL/lbm/core/math/vector.hpp>

namespace opencal::lbm::dynamics {

/**
 * @brief Computes macroscopic density from distribution functions.
 * 
 * @tparam Lattice The lattice descriptor (e.g. D2Q9, D3Q19, D3Q27)
 * @tparam PdfAccessor A callable or object that returns f_i given direction i.
 * @param f The pdf accessor.
 * @return core::real_t Computed density rho.
 */
template <typename Lattice, typename PdfAccessor>
inline core::real_t compute_rho(const PdfAccessor& f) {
    core::real_t rho = 0.0;
    for (int i = 0; i < Lattice::Q; ++i) {
        rho += f(i);
    }
    return rho;
}

/**
 * @brief Computes macroscopic velocity (generic dimension) from distribution functions.
 * 
 * @tparam Lattice The lattice descriptor.
 * @tparam PdfAccessor A callable or object that returns f_i given direction i.
 * @param f The pdf accessor.
 * @param rho The previously computed density.
 * @return core::Vector<core::real_t, Lattice::D> The computed velocity vector.
 */
template <typename Lattice, typename PdfAccessor>
inline core::Vector<core::real_t, Lattice::D> compute_velocity(const PdfAccessor& f, core::real_t rho) {
    core::Vector<core::real_t, Lattice::D> j; // default constructor calls zero()
    
    for (int i = 0; i < Lattice::Q; ++i) {
        core::real_t fi = f(i);
        j[0] += fi * static_cast<core::real_t>(Lattice::cx[i]);
        j[1] += fi * static_cast<core::real_t>(Lattice::cy[i]);
        if constexpr (Lattice::D >= 3) {
            j[2] += fi * static_cast<core::real_t>(Lattice::cz[i]);
        }
    }
    
    j.scale(1.0 / rho); // Using new scale API
    return j;
}

} // namespace opencal::lbm::dynamics
