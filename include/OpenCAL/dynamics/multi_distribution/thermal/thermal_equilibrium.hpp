#pragma once

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::dynamics::thermal
{

    /**
     * @brief Equilibrium distribution for the thermal ADE-LBM.
     *
     * The passive-scalar equilibrium for temperature is:
     *
     *   g_i^eq(T, u) = w_i · T · (1 + c_i·u / cs_T²)
     *
     * where:
     *   - T is the macroscopic temperature
     *   - u is the fluid velocity (from Navier-Stokes solver)
     *   - cs_T² is the thermal lattice sound speed squared
     *
     * This is a first-order (linear in u) equilibrium, sufficient for
     * the advection-diffusion equation. The second-order term is not
     * needed because temperature is a scalar (not momentum-conserving).
     *
     * @tparam ThermalLattice  Thermal lattice descriptor (D2Q5 or D3Q7).
     */
    template <typename ThermalLattice>
    inline core::real_t compute_geq(int i, core::real_t T,
                                    const core::Vector<core::real_t, ThermalLattice::D> &u)
    {
        core::real_t cu = 0;
        for (int d = 0; d < ThermalLattice::D; ++d)
        {
            cu += static_cast<core::real_t>(ThermalLattice::c[i][d]) * u[d];
        }

        core::real_t uu = 0;
        for (int d = 0; d < ThermalLattice::D; ++d)
            uu += u[d] * u[d];
        return ThermalLattice::w[i] * T *
               (1.0 + cu / ThermalLattice::cs_sq +
                (cu * cu) / (2.0 * ThermalLattice::cs_sq * ThermalLattice::cs_sq) -
                uu / (2.0 * ThermalLattice::cs_sq));
    }

} // namespace opencal::dynamics::thermal
