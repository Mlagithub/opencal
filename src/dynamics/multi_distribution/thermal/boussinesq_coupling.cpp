#include <OpenCAL/dynamics/multi_distribution/thermal/boussinesq_coupling.hpp>

#include <OpenCAL/core/constants.hpp>

namespace opencal::dynamics::thermal
{

    BoussinesqForce::BoussinesqForce(const opencal::representation::pdf::ScalarView &temperature,
                                     domain::ForceView &force_field,
                                     core::span<const core::Index> fluid_nodes, core::real_t g_beta,
                                     core::real_t T_ref, int gravity_dir)
        : temperature_(temperature), force_field_(force_field),
          fluid_nodes_(fluid_nodes.begin(), fluid_nodes.end()), g_beta_(g_beta), T_ref_(T_ref),
          gravity_dir_(gravity_dir)
    {
    }

    void BoussinesqForce::execute(int /*current_parity*/, core::Index /*step*/)
    {
        for (core::Index idx : fluid_nodes_)
        {
            core::real_t T = temperature_(idx);
            core::real_t buoy = core::RHO_0 * g_beta_ * (T - T_ref_);
            auto F = force_field_.force(idx);
            if (gravity_dir_ == 0)
                F[0] += buoy;
            else if (gravity_dir_ == 1)
                F[1] += buoy;
            else
                F[2] += buoy;
            force_field_.set_force(idx, F);
        }
    }

} // namespace opencal::dynamics::thermal
