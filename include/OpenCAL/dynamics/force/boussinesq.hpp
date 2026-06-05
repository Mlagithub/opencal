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
 * Implements the buoyancy body force via the Boussinesq approximation:
 *
 *   F_buoy = ρ₀ · g · β · (T - T_ref) · ê_gravity
 *
 * NOTE: This file corresponds to the spec's `buoyancy.hpp`.
 * The implementation uses the formal "Boussinesq" name for accuracy.
 *
 * Implements ISweep directly — runs in Phase A (pre-collision),
 * AFTER scheduler's ForceField::clear(), so the force survives.
 */
class BoussinesqForce : public core::ISweep {
public:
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

    void execute(int /*current_parity*/, core::Index /*step*/) override
    {
        for (core::Index idx : fluid_nodes_) {
            core::real_t T = temperature_(idx);
            core::real_t buoy = core::RHO_0 * g_beta_ * (T - T_ref_);
            auto F = force_field_.force(idx);
            if (gravity_dir_ == 0)      F[0] += buoy;
            else if (gravity_dir_ == 1) F[1] += buoy;
            else                        F[2] += buoy;
            force_field_.set_force(idx, F);
        }
    }

    void set_g_beta(core::real_t g_beta) { g_beta_ = g_beta; }
    core::real_t g_beta() const { return g_beta_; }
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
