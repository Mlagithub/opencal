#pragma once

#include <OpenCAL/core/interfaces/ISweep.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <vector>

namespace opencal::dynamics::force {

/**
 * @brief Boussinesq buoyancy force for thermal convection.
 *
 * Implements the buoyancy body force via the Boussinesq approximation:
 *
 *   F_buoy = ρ₀ · g · β · (T - T_ref) · ê_gravity
 *
 * Implements ISweep directly — runs in Phase A (pre-collision),
 * AFTER scheduler's ForceView::clear(), so the force survives.
 */
class BoussinesqForce : public core::ISweep {
public:
    BoussinesqForce(const domain::ScalarView& temperature,
                    domain::ForceView& force_field,
                    core::span<const core::Index> fluid_nodes,
                    core::real_t g_beta,
                    core::real_t T_ref,
                    int gravity_dir = 1);

    void execute(int current_parity, core::Index step) override;

    void set_g_beta(core::real_t g_beta) { g_beta_ = g_beta; }
    core::real_t g_beta() const { return g_beta_; }
    void set_T_ref(core::real_t T_ref) { T_ref_ = T_ref; }
    core::real_t T_ref() const { return T_ref_; }

private:
    const domain::ScalarView& temperature_;
    domain::ForceView& force_field_;
    std::vector<core::Index> fluid_nodes_;
    core::real_t g_beta_;
    core::real_t T_ref_;
    int gravity_dir_;
};

} // namespace opencal::dynamics::force
