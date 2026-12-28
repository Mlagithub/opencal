#pragma once
// ============================================================================
//  distribution_spec.hpp — typed inter-distribution coupling declarations
// ============================================================================
//
//  Coupling is a closed set owned by the physics models.  Each alternative
//  carries fully parsed values, so the pipeline never re-reads YAML and no
//  string kind / untyped payload can enter the compile path.

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

#include <string>
#include <variant>

namespace opencal
{

    /// Shan-Chen pseudopotential force on one fluid distribution.
    struct PseudopotentialCoupling
    {
        int target = 0;
        double G = -5.0;
        double gravity = -5e-6;
        double wall_psi = 1.0;
    };

    /// Boussinesq buoyancy: temperature source drives a force on the target.
    struct BoussinesqCoupling
    {
        int source = 1;
        int target = 0;
        double g_beta = 0.0;
        double T_ref = 0.5;
        int gravity_dir = 1;
    };

    /// Phase-field coupling between the order-parameter block and the fluid.
    struct PhaseFieldCoupling
    {
        int source = 1;
        int target = 0;
        double beta = 1.0;
        double kappa = 0.01;
        double phi_A = -1.0;
        double phi_B = 1.0;
        double rho_A = 1.0;
        double rho_B = 1.0;
        core::Vector<core::real_t, 3> gravity{0, 0, 0};
        double mobility = 0.1;
        bool consistent_flux = false;
        std::string equation = "AllenCahn";
    };

    using CouplingSpec =
        std::variant<PseudopotentialCoupling, BoussinesqCoupling, PhaseFieldCoupling>;

} // namespace opencal
