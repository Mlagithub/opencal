#pragma once

#include <OpenCAL/core/interfaces/ISweep.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/domain/scalar_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <span>
#include <vector>

namespace opencal::lbm::dynamics::force {

/**
 * @brief Boussinesq buoyancy force for thermal convection.
 *
 * Computes the buoyancy body force from the temperature field:
 *
 *   F_buoy = ρ₀ · g · β · (T - T_ref) · ê_gravity
 *
 * where:
 *   - ρ₀ is the reference density (core::RHO_0)
 *   - g is the gravitational acceleration magnitude (signed, lattice units)
 *   - β is the thermal expansion coefficient
 *   - T_ref is the reference temperature
 *   - ê_gravity is the unit vector in the gravity direction
 *
 * This force is written into the ForceField in Phase A (pre-collision),
 * where it is consumed by the fluid collision operator (BGK/TRT/MRT etc.)
 * via the body-force velocity shift u_eq = u + τ · F / ρ.
 *
 * The Boussinesq approximation:
 *   - Density variations are neglected except in the buoyancy term
 *   - Valid for small ΔT (Δρ/ρ₀ ≪ 1)
 *   - Viscous dissipation and pressure work are neglected
 *
 * Rayleigh number: Ra = g · β · ΔT · H³ / (ν · α)
 * Prandtl number:  Pr = ν / α
 *
 * Usage:
 * @code
 *   BoussinesqForce buoyancy(temperature, force_field, Nx, Ny,
 *                              g_beta, T_ref, gravity_dir, fluid_nodes);
 *   scheduler.add_pre_collision_sweep(
 *       std::make_shared<PreCollisionSweep>(...));
 * @endcode
 *
 * Note: This class implements ISweep directly (not IDynamics) because
 * it only writes forces — no collision occurs here.
 */
class BoussinesqForce : public core::ISweep {
public:
    /**
     * @param temperature  Macroscopic temperature field (read).
     * @param force_field  Force field to write buoyancy into.
     * @param fluid_macro  Macroscopic field (for per-node ρ, optional correction).
     * @param fluid_nodes  Indices of fluid nodes.
     * @param g_beta       Product g · β (lattice units).
     *                     Sign determines direction: positive = upward,
     *                     negative = downward.
     * @param T_ref        Reference temperature (typically (T_hot+T_cold)/2).
     * @param Nx,Ny,Nz     Grid dimensions.
     * @param gravity_dir  Gravity direction: 0=x, 1=y, 2=z (default 1 = y-down).
     */
    BoussinesqForce(const domain::ScalarField& temperature,
                    domain::ForceField& force_field,
                    std::span<const core::Index> fluid_nodes,
                    core::real_t g_beta,
                    core::real_t T_ref,
                    int gravity_dir = 1)
        : temperature_(temperature),
          force_field_(force_field),
          fluid_nodes_(fluid_nodes.begin(), fluid_nodes.end()),
          g_beta_(g_beta),
          T_ref_(T_ref),
          gravity_dir_(gravity_dir)
    {}

    /// ISweep interface: compute buoyancy force for all fluid nodes.
    void execute(int /*current_parity*/, core::Index /*step*/) override
    {
        // The ForceField is cleared by Scheduler before Phase A.
        // We ADD the buoyancy contribution (allowing other forces
        // to also write into the ForceField).
        for (core::Index idx : fluid_nodes_) {
            core::real_t T = temperature_(idx);
            core::real_t buoy = core::RHO_0 * g_beta_ * (T - T_ref_);

            // Add to existing force (allows superposition with other forces)
            auto F = force_field_.force(idx);

            // Apply in gravity direction
            if (gravity_dir_ == 0)      F[0] += buoy;  // x-gravity
            else if (gravity_dir_ == 1) F[1] += buoy;  // y-gravity (default)
            else                        F[2] += buoy;  // z-gravity

            force_field_.set_force(idx, F);
        }
    }

    /// Set the g·β product (e.g., from Rayleigh number).
    void set_g_beta(core::real_t g_beta) { g_beta_ = g_beta; }
    core::real_t g_beta() const { return g_beta_; }

    /// Set reference temperature.
    void set_T_ref(core::real_t T_ref) { T_ref_ = T_ref; }
    core::real_t T_ref() const { return T_ref_; }

private:
    const domain::ScalarField& temperature_;
    domain::ForceField& force_field_;
    std::vector<core::Index> fluid_nodes_;
    core::real_t g_beta_;
    core::real_t T_ref_;
    int gravity_dir_;
};

} // namespace opencal::lbm::dynamics::force
