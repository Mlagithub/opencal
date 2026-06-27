#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/pseudopotential_dynamics.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/eos.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/boussinesq_coupling.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/phase_field_coupling.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential.hpp>
#include <OpenCAL/dynamics/extra_data_view.hpp>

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
            else if (c.type == "PhaseField")
                register_phasefield(sim, c);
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

    void InteractionRegistry::register_phasefield(SimulationAssembly &sim,
                                                  const CouplingSpec &spec)
    {
        if (spec.sources.empty() || spec.targets.empty())
            return;
        int src_idx = spec.sources[0];  // phase_field distribution
        int tgt_idx = spec.targets[0];  // fluid distribution
        if (src_idx >= static_cast<int>(sim.distributions.size()) ||
            tgt_idx >= static_cast<int>(sim.distributions.size()))
        {
            OPENCAL_ERROR("InteractionRegistry: PhaseField source/target index out of bounds");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", "Source/target index out of bounds");
            return;
        }

        auto &src_dist = sim.distributions[src_idx];
        auto &tgt_dist = sim.distributions[tgt_idx];

        // Find order_parameter scalar view in source distribution
        auto it_phi = src_dist.scalar_views.find("order_parameter");
        if (it_phi == src_dist.scalar_views.end())
        {
            OPENCAL_ERROR("InteractionRegistry: PhaseField source has no 'order_parameter' scalar field");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", "Source has no order_parameter scalar field");
            return;
        }
        if (!src_dist.force_view)
        {
            OPENCAL_ERROR("InteractionRegistry: PhaseField source has no force field");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", "Source has no force field");
            return;
        }
        if (!tgt_dist.force_view)
        {
            OPENCAL_ERROR("InteractionRegistry: PhaseField target (fluid) has no force field");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", "Target has no force field");
            return;
        }
        if (!tgt_dist.has_macro_fields)
        {
            OPENCAL_ERROR("InteractionRegistry: PhaseField target (fluid) has no macro fields");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", "Target has no macro fields");
            return;
        }

        double beta    = param_get<double>(spec.params, "beta", 1.0);
        double kappa   = param_get<double>(spec.params, "kappa", 0.01);
        double phi_A   = param_get<double>(spec.params, "phi_A", -1.0);
        double phi_B   = param_get<double>(spec.params, "phi_B", 1.0);
        double rho_A   = param_get<double>(spec.params, "rho_A", 1.0);
        double rho_B   = param_get<double>(spec.params, "rho_B", 1.0);
        core::Vector<core::real_t, 3> gravity_vec{
            static_cast<core::real_t>(param_get<double>(spec.params, "gravity_x", 0.0)),
            static_cast<core::real_t>(param_get<double>(spec.params, "gravity_y", 0.0)),
            static_cast<core::real_t>(param_get<double>(spec.params, "gravity_z", 0.0))};
        double mobility = param_get<double>(spec.params, "M", 0.1);
        bool consistent_flux = param_get<bool>(spec.params, "consistent_flux", false);
        std::string equation = param_get<std::string>(spec.params, "equation", std::string("AllenCahn"));

        auto fluid = sim.index_lists->fluid();
        if (!fluid.empty())
        {
            // Create PhaseFieldCoupling based on fluid lattice
            dispatch_by_lattice(tgt_dist.lattice_tag, [&](auto lat) {
                using L = typename decltype(lat)::type;

                using ChemPot = dynamics::phase_field::template ChemicalPotential<L>;
                ChemPot chem(
                    static_cast<core::real_t>(beta),
                    static_cast<core::real_t>(kappa),
                    static_cast<core::real_t>(phi_A),
                    static_cast<core::real_t>(phi_B));

                using PFC = dynamics::phase_field::template PhaseFieldCoupling<L>;
                auto pf_coupling = std::make_shared<PFC>(
                    it_phi->second,        // order_parameter ScalarView
                    *src_dist.force_view,  // phase_field ForceView (output: μ)
                    *tgt_dist.macro_view,  // fluid MacroView (output: ρ(φ))
                    *tgt_dist.force_view,  // fluid ForceView (output: F_s)
                    core::span<const core::Index>(fluid.data(), fluid.size()),
                    chem,
                    static_cast<core::real_t>(rho_A),
                    static_cast<core::real_t>(rho_B),
                    static_cast<core::real_t>(phi_A),
                    static_cast<core::real_t>(phi_B),
                    gravity_vec,
                    static_cast<core::real_t>(mobility),
                    consistent_flux,
                    equation);

                // Register m^(φC) and ∇ρ channels in fluid ExtraDataView
                // for ZCS collision operator access.
                //
                // Handle layout (must match extra_handles.hpp):
                //   M_PHI_C  = 0 → slots 0..D-1
                //   GRAD_RHO = 3 → slots 3..3+D-1
                // For D=2: slot 2 is padded; for D=3: no padding needed.
                if (consistent_flux) {
                    auto& extra = tgt_dist.extra_data;
                    constexpr int D = L::D;

                    // Register m^(φC) components contiguously at M_PHI_C=0
                    for (int d = 0; d < D; ++d) {
                        extra.reg_scalar_in_ptr(
                            "m_phi_c_" + std::to_string(d),
                            pf_coupling->m_phi_c_data(d));
                    }

                    // Pad unused slots between M_PHI_C and GRAD_RHO
                    for (int d = D; d < 3; ++d) {
                        extra.reg_scalar_in_ptr("_pad_mc_gr", nullptr);
                    }

                    // Register ∇ρ components contiguously at GRAD_RHO=3
                    for (int d = 0; d < D; ++d) {
                        extra.reg_scalar_in_ptr(
                            "grad_rho_" + std::to_string(d),
                            pf_coupling->grad_rho_data(d));
                    }
                }

                // Register ∇μ channels in scalar ExtraDataView for Cahn-Hilliard
                if (equation == "CahnHilliard") {
                    auto& scalar_extra = src_dist.extra_data;
                    constexpr int D = L::D;
                    // Handle layout: LAMBDA_N=0 occupies 0..D-1,
                    // GRAD_MU=3 occupies 3..3+D-1.
                    // Pad slots D through 2 with nullptr.
                    for (int d = D; d < 3; ++d) {
                        scalar_extra.reg_scalar_in_ptr("_pad_ln_gm", nullptr);
                    }
                    for (int d = 0; d < D; ++d) {
                        scalar_extra.reg_scalar_in_ptr(
                            "grad_mu_" + std::to_string(d),
                            pf_coupling->grad_mu_data(d));
                    }
                }

                sim.scheduler->add_pre_collision_sweep(std::move(pf_coupling));
            });
        }

        OPENCAL_INFO("InteractionRegistry: PhaseField coupling registered (β=", beta,
                     ", κ=", kappa, ", ρ_A=", rho_A, ", ρ_B=", rho_B, ")");
    }

} // namespace opencal
