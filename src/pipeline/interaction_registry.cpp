#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/pseudopotential_dynamics.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/eos.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/boussinesq_coupling.hpp>

namespace opencal
{

    void InteractionRegistry::apply(SimulationAssembly &sim,
                                    const std::vector<CouplingSpec> &couplings)
    {
        for (auto &c : couplings)
        {
            if (c.type == "Pseudopotential")
                register_pseudopotential(sim, c);
            else if (c.type == "Boussinesq")
                register_boussinesq(sim, c);
            else
            {
                OPENCAL_ERROR("InteractionRegistry: unknown coupling type '", c.type, "'");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", "Unknown coupling type: " + c.type);
            }
        }
    }

    void InteractionRegistry::register_pseudopotential(SimulationAssembly &sim,
                                                       const CouplingSpec &spec)
    {
        using namespace dynamics::multiphase;

        double G = param_get<double>(spec.params, "G", -5.0);
        double gravity = param_get<double>(spec.params, "gravity", -5e-6);
        double wall_psi = param_get<double>(spec.params, "wall_psi", 1.0);

        for (int idx : spec.targets)
        {
            if (idx < 0 || idx >= static_cast<int>(sim.distributions.size()))
            {
                OPENCAL_ERROR("InteractionRegistry: Pseudopotential target index out of bounds");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", "Target index out of bounds");
                continue;
            }
            auto &d = sim.distributions[idx];
            if (!d.has_macro_fields)
                continue;

            dispatch_by_lattice(d.lattice_tag, [&](auto lat)
                                {
            using L = typename decltype(lat)::type;
            if (!d.dynamics) return;

            auto& pdfs = d.pdf_view<L>();
            auto eos = ShanChenEOS(1.0);
            auto sc_dyn = std::make_shared<PseudopotentialDynamics<L, ShanChenEOS>>(
                pdfs, *d.macro_view, *sim.flag_field, d.dynamics, eos,
                static_cast<core::real_t>(G));
            sc_dyn->set_wall_psi(static_cast<core::real_t>(wall_psi));
            sc_dyn->set_gravity(static_cast<core::real_t>(gravity), 1);
            if (d.force_view) {
                // Both the SC wrapper and the base BGK need the ForceView:
                // - SC writes interaction force during pre_collision_hook
                // - BGK reads it during collision (Guo force shift)
                d.dynamics->set_force_field(&d.force_view.value());
                sc_dyn->set_force_field(&d.force_view.value());
            }

            d.dynamics = sc_dyn;  // replace with Shan-Chen wrapper

            // Register pre-collision sweep
            auto fluid = sim.index_lists->fluid();
            if (!fluid.empty())
                sim.scheduler->add_pre_collision_sweep(
                    std::make_shared<pipeline::PreCollisionSweep>(
                        *sc_dyn, sim.index_lists, core::NodeFlag::FLUID)); });
        }
    }

    void InteractionRegistry::register_boussinesq(SimulationAssembly &sim,
                                                  const CouplingSpec &spec)
    {
        if (spec.sources.empty() || spec.targets.empty())
            return;
        int src_idx = spec.sources[0];
        int tgt_idx = spec.targets[0];
        if (src_idx >= static_cast<int>(sim.distributions.size()) ||
            tgt_idx >= static_cast<int>(sim.distributions.size()))
        {
            OPENCAL_ERROR("InteractionRegistry: Boussinesq source/target index out of bounds");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", "Source/target index out of bounds");
            return;
        }

        auto &src_dist = sim.distributions[src_idx];
        auto &tgt_dist = sim.distributions[tgt_idx];

        // Find temperature scalar view
        auto it_T = src_dist.scalar_views.find("temperature");
        if (it_T == src_dist.scalar_views.end())
        {
            OPENCAL_ERROR("InteractionRegistry: Boussinesq source has no 'temperature' scalar field");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", "Source has no temperature scalar field");
            return;
        }
        if (!tgt_dist.force_view)
        {
            OPENCAL_ERROR("InteractionRegistry: Boussinesq target has no force field");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", "Target has no force field");
            return;
        }

        double g_beta = param_get<double>(spec.params, "g_beta", 0.0);
        double T_ref = param_get<double>(spec.params, "T_ref", 0.5);
        int gravity_dir = static_cast<int>(param_get<int64_t>(spec.params, "gravity_dir", int64_t(1)));

        auto fluid = sim.index_lists->fluid();
        if (!fluid.empty())
        {
            auto bf = std::make_shared<dynamics::thermal::BoussinesqForce>(
                it_T->second, *tgt_dist.force_view,
                core::span<const core::Index>(fluid.data(), fluid.size()),
                static_cast<core::real_t>(g_beta),
                static_cast<core::real_t>(T_ref),
                gravity_dir);
            sim.scheduler->add_pre_collision_sweep(std::move(bf));
        }
    }

} // namespace opencal
