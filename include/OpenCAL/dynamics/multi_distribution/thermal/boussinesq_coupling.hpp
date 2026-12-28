#pragma once

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <vector>

namespace opencal::dynamics::thermal
{

    /**
     * @brief Boussinesq buoyancy coupling — thermal → fluid force.
     *
     * Implements the buoyancy body force via the Boussinesq approximation:
     *
     *   F_buoy = ρ₀ · g·β · (T - T_ref) · ê_gravity
     *
     * Part of the thermal multi-distribution subsystem. Reads temperature
     * from the thermal distribution and writes buoyancy force to the fluid
     * distribution's ForceView.
     *
     * Registered as a pre-collision sweep (Phase A), so it runs AFTER
     * the scheduler's ForceView::clear(), and the force survives to be
     * consumed by Phase B collision.
     */
    class BoussinesqForce : public core::ISweep
    {
      public:
        BoussinesqForce(const opencal::representation::pdf::ScalarView &temperature,
                        domain::ForceView &force_field, core::span<const core::Index> fluid_nodes,
                        core::real_t g_beta, core::real_t T_ref, int gravity_dir = 1);

        void execute(int current_parity, core::Index step) override;

        void set_g_beta(core::real_t g_beta)
        {
            g_beta_ = g_beta;
        }
        core::real_t g_beta() const
        {
            return g_beta_;
        }
        void set_T_ref(core::real_t T_ref)
        {
            T_ref_ = T_ref;
        }
        core::real_t T_ref() const
        {
            return T_ref_;
        }

      private:
        const opencal::representation::pdf::ScalarView &temperature_;
        domain::ForceView &force_field_;
        std::vector<core::Index> fluid_nodes_;
        core::real_t g_beta_;
        core::real_t T_ref_;
        int gravity_dir_;
    };

} // namespace opencal::dynamics::thermal
