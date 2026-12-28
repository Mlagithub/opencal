#pragma once
// ============================================================================
//  unit_system.hpp — Palabos-style physical ⇄ lattice scaling (cold path only)
// ============================================================================
//
//  Single owner of every unit conversion, modelled on Palabos
//  plb::IncomprFlowParam (src/core/units.h):
//
//      dx      = L0 / Resolution
//      L_lat   = ReLength / dx
//      nu_lat  = u_lat · L_lat / Re     (equivalently ν_phys · dt / dx²)
//      tau     = 3 · nu_lat + 1/2       (cs² = 1/3)
//      dt      = dx · u_lat / U0        (U0 = Physics.ReferenceVelocity)
//
//  Physics.Re is the only viscosity input in the schema; nu_lat and tau are
//  derived here so the PDF and moment paths (and the multiphase models)
//  consume exactly the same numbers.  Physics models never re-derive dx,
//  nu or tau; they read `Config::units`.

#include <OpenCAL/core/constants.hpp>

#include <cmath>

namespace opencal::core
{

    /// Resolved unit scaling for one case.  Built once by Config::apply_setup()
    /// after the grid exists and never touched inside the time-stepping loop.
    struct UnitSystem
    {
        // ── Resolved inputs ───────────────────────────────────────────────────
        double L0 = 0.0;             ///< characteristic physical length [m]
        double dx = 0.0;             ///< lattice spacing [m]
        int resolution = 0;          ///< cells across L0
        double u_lb = DEFAULT_U_LBM; ///< characteristic lattice velocity
        double Re = 0.0;             ///< Reynolds number (has_re)
        double ReLength = 0.0;       ///< physical length Re is measured against [m]
        double U0 = 0.0;             ///< physical reference velocity [m/s]

        // ── Derived ───────────────────────────────────────────────────────────
        double nu_lat = 0.0; ///< kinematic viscosity in lattice units
        double dt = 0.0;     ///< physical time step [s]; 0 when U0 is unset

        bool has_re = false;

        /// True when the scaling is complete enough to drive a flow model.
        bool resolved() const
        {
            return has_re && dx > 0.0 && nu_lat > 0.0;
        }

        /// Length Re is measured against, in lattice units.
        double L_re_lat() const
        {
            return ReLength / dx;
        }

        /// Relaxation time tau = 3·nu_lat + 1/2.
        double tau() const
        {
            return 3.0 * nu_lat + 0.5;
        }
        double omega() const
        {
            return 1.0 / tau();
        }

        /// Speed of sound of the D2Q9/D3Q19/D3Q27 family.
        static double cs()
        {
            return std::sqrt(1.0 / 3.0);
        }
        double Mach() const
        {
            return u_lb / cs();
        }

        /// Physical kinematic viscosity; defined only when dt is known.
        double nu_phys() const
        {
            return dt > 0.0 ? nu_lat * dx * dx / dt : 0.0;
        }
    };

} // namespace opencal::core
