#pragma once

#include <OpenCAL/core/assert_policy.hpp>

#include <cmath>

#include "types.hpp"

namespace opencal::core
{

    struct PhysicalParams
    {
        real_t length;         // Characteristic length (m)
        real_t velocity;       // Characteristic velocity (m/s)
        real_t kinematic_visc; // Kinematic viscosity (m^2/s)
        real_t density;        // Fluid density (kg/m^3)
    };

    struct LatticeParams
    {
        real_t dx;     // Lattice spacing
        real_t dt;     // Time step
        real_t tau;    // Relaxation time
        real_t omega;  // Relaxation frequency (1.0 / tau)
        real_t u_lbm;  // Characteristic velocity in lattice units
        real_t nu_lbm; // Kinematic viscosity in lattice units
        Index N;       // Characteristic length in lattice units (resolution)
    };

    /**
     * @brief Converts physical parameters to lattice parameters based on a chosen resolution and lattice velocity.
     *
     * @param phys The physical parameters (length, velocity, viscosity).
     * @param resolution The desired number of grid points for the characteristic length.
     * @param max_lbm_velocity The characteristic velocity in lattice units (must be < cs ~ 0.577).
     *                         Usually chosen around 0.05 to 0.1 to stay in the incompressible regime.
     * @param cs_sq Speed of sound squared of the lattice model (e.g. 1/3 for D2Q9, D3Q19, D3Q27).
     * @return LatticeParams
     */
    inline LatticeParams convert_to_lattice(const PhysicalParams &phys, Index resolution,
                                            real_t max_lbm_velocity = 0.05,
                                            real_t cs_sq = 1.0 / 3.0)
    {
        ASSERT_ARG_VALID(resolution > 0, "resolution", "Resolution must be > 0");
        ASSERT_ARG_VALID(max_lbm_velocity > 0.0 && max_lbm_velocity < std::sqrt(cs_sq),
                         "max_lbm_velocity", "Must be in subsonic incompressible regime");

        LatticeParams lbm;
        lbm.N = resolution;
        lbm.dx = phys.length / static_cast<real_t>(lbm.N);

        lbm.u_lbm = max_lbm_velocity;
        lbm.dt = (lbm.u_lbm / phys.velocity) * lbm.dx;

        // nu_lbm = nu_phys * (dt / dx^2)
        lbm.nu_lbm = phys.kinematic_visc * (lbm.dt / (lbm.dx * lbm.dx));

        // nu_lbm = cs^2 * (tau - 0.5)
        lbm.tau = (lbm.nu_lbm / cs_sq) + 0.5;

        ASSERT_REQUIRE(lbm.tau > 0.5, "Relaxation time tau must be > 0.5 for stability");

        lbm.omega = 1.0 / lbm.tau;

        return lbm;
    }

} // namespace opencal::core
