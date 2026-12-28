#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::dynamics::thermal
{

    /**
     * @brief Compute macroscopic temperature from thermal distributions.
     *
     * Temperature in the thermal ADE-LBM is the zeroth moment:
     *
     *   T = Σ_i g_i
     *
     * @tparam ThermalLattice  Thermal lattice (D2Q5 or D3Q7).
     * @tparam PdfAccessor     Callable returning g_i for direction i.
     */
    template <typename ThermalLattice, typename PdfAccessor>
    inline core::real_t compute_temperature(const PdfAccessor &g)
    {
        core::real_t T = 0.0;
        for (int i = 0; i < ThermalLattice::Q; ++i)
        {
            T += g(i);
        }
        return T;
    }

} // namespace opencal::dynamics::thermal
