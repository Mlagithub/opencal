#pragma once
// ============================================================================
//  equilibrium.hpp — OPENCAL_HOST_DEV equilibrium distribution function
// ============================================================================
//
//  The primary signature takes a raw C array `const real_t u[]` so the same
//  function can be called from host and device code.  The vector overload
//  delegates to it for CPU convenience.
//
//  The formula lives in dynamics/rules/bgk_rule.hpp; this header only keeps
//  the historical `compute_feq` surface that existing callers name.

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>

namespace opencal::dynamics
{

    /**
     * @brief Computes the equilibrium distribution function (f^eq_i).
     *
     * Delegates to rules::equilibrium, which is the single definition of the
     * second-order expansion and the only place the lattice weight and speed of
     * sound enter it.
     *
     * @tparam Lattice The lattice descriptor (e.g. D2Q9, D3Q19, D3Q27)
     * @param i The discrete velocity direction index.
     * @param rho Macroscopic density.
     * @param u Macroscopic velocity as raw array (device-compatible).
     * @return core::real_t The equilibrium value for direction i.
     */
    template <typename Lattice>
    OPENCAL_HOST_DEV inline core::real_t compute_feq(int i, core::real_t rho,
                                                     const core::real_t u[])
    {
        return rules::equilibrium<Lattice>(i, rho, u);
    }

    /**
     * @brief Vector overload — delegates to raw-array version for CPU convenience.
     *
     * Kept host-only because Vector::data_ptr() is not marked for device use; GPU
     * code calls the raw-array overload directly.
     */
    template <typename Lattice>
    inline core::real_t compute_feq(int i, core::real_t rho,
                                    const core::Vector<core::real_t, Lattice::D> &u)
    {
        return compute_feq<Lattice>(i, rho, u.data_ptr());
    }

} // namespace opencal::dynamics
