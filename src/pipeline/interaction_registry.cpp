#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/pdf_scheme_access.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/shan_chen_force_sweep.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/eos.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/boussinesq_coupling.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/phase_field_coupling.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>
#include <OpenCAL/io/logger.hpp>

namespace opencal
{

    InteractionRegistry &interaction_registry()
    {
        return InteractionRegistry::instance();
    }

    void apply_interactions(SimulationAssembly &sim,
                            const std::vector<CouplingSpec> &couplings)
    {
        for (auto &c : couplings)
        {
            auto handler = interaction_registry().try_create(c.type);
            if (!handler)
            {
                OPENCAL_ERROR("InteractionRegistry: unknown coupling type '", c.type, "'");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", "Unknown coupling type: " + c.type);
                continue;
            }
            handler(sim, c);
        }
    }

    void register_pseudopotential(SimulationAssembly &sim,
                                  const CouplingSpec &spec)
    {
        using namespace dynamics::multiphase;

        double G = core::get_val_or<double>(spec.config, "G", -5.0);
        double gravity = core::get_val_or<double>(spec.config, "gravity", -5e-6);
        double wall_psi = core::get_val_or<double>(spec.config, "wall_psi", 1.0);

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
            if (!d.engine) return;
            if (!d.force_view) {
                OPENCAL_ERROR("InteractionRegistry: Pseudopotential target has no force field");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "Pseudopotential target has no force field");
                return;
            }

            auto& pdfs = d.pdf_view<L>();
            auto* pdf_scheme = dynamic_cast<opencal::scheme::IPdfScheme*>(d.engine.get());
            if (!pdf_scheme) {
                OPENCAL_ERROR("InteractionRegistry: Pseudopotential target is not a PDF scheme");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "Pseudopotential target is not a PDF scheme");
                return;
            }
            // The scheme reads ForceView during collision; the sweep below
            // writes it in Phase A.
            pdf_scheme->set_force_field(&d.force_view.value());

            auto fluid = sim.index_lists->fluid();
            if (!fluid.empty()) {
                auto sweep = std::make_shared<ShanChenForceSweep<L, ShanChenEOS>>(
                    pdfs, *d.macro_view, *sim.flag_field, *d.force_view,
                    ShanChenEOS(1.0),
                    static_cast<core::real_t>(G),
                    static_cast<core::real_t>(wall_psi),
                    static_cast<core::real_t>(gravity), 1,
                    core::span<const core::Index>(fluid.data(), fluid.size()));
                as_pdf_scheme(sim)->add_pre_collision_sweep(std::move(sweep));
            } });
        }
    }

    void register_boussinesq(SimulationAssembly &sim,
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

        double g_beta = core::get_val_or<double>(spec.config, "g_beta", 0.0);
        double T_ref = core::get_val_or<double>(spec.config, "T_ref", 0.5);
        int gravity_dir = static_cast<int>(core::get_val_or<int64_t>(spec.config, "gravity_dir", int64_t(1)));

        auto fluid = sim.index_lists->fluid();
        if (!fluid.empty())
        {
            auto bf = std::make_shared<dynamics::thermal::BoussinesqForce>(
                it_T->second, *tgt_dist.force_view,
                core::span<const core::Index>(fluid.data(), fluid.size()),
                static_cast<core::real_t>(g_beta),
                static_cast<core::real_t>(T_ref),
                gravity_dir);
            as_pdf_scheme(sim)->add_pre_collision_sweep(std::move(bf));
        }
    }

    void register_phasefield(SimulationAssembly &sim,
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

        double beta    = core::get_val_or<double>(spec.config, "beta", 1.0);
        double kappa   = core::get_val_or<double>(spec.config, "kappa", 0.01);
        double phi_A   = core::get_val_or<double>(spec.config, "phi_A", -1.0);
        double phi_B   = core::get_val_or<double>(spec.config, "phi_B", 1.0);
        double rho_A   = core::get_val_or<double>(spec.config, "rho_A", 1.0);
        double rho_B   = core::get_val_or<double>(spec.config, "rho_B", 1.0);
        auto gv = core::get_vec_or<core::real_t, 3>(spec.config, "gravity", {0,0,0});
        core::Vector<core::real_t, 3> gravity_vec{gv[0], gv[1], gv[2]};
        double mobility = core::get_val_or<double>(spec.config, "M", 0.1);
        bool consistent_flux = core::get_val_or<bool>(spec.config, "consistent_flux", false);
        std::string equation = core::get_val_or<std::string>(spec.config, "equation", std::string("AllenCahn"));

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

                // Bind m^(φC) and ∇ρ channels in fluid ChannelStorage
                // for ZCS collision operator access.
                if (consistent_flux) {
                    auto& ch = tgt_dist.channels;
                    constexpr int D = L::D;

                    // Bind m^(φC) vector at MPhiC<D>::base_slot=0 (D components)
                    const core::real_t* m_phi_c_comps[3] = {};
                    for (int d = 0; d < D; ++d)
                        m_phi_c_comps[d] = pf_coupling->m_phi_c_data(d);
                    ch.bind_vector_in<dynamics::channel::MPhiC<D>>(m_phi_c_comps);

                    // Bind ∇ρ vector at GradRho<D>::base_slot=3 (D components)
                    const core::real_t* grad_rho_comps[3] = {};
                    for (int d = 0; d < D; ++d)
                        grad_rho_comps[d] = pf_coupling->grad_rho_data(d);
                    ch.bind_vector_in<dynamics::channel::GradRho<D>>(grad_rho_comps);
                }

                // Bind ∇μ channels in scalar ChannelStorage for Cahn-Hilliard
                if (equation == "CahnHilliard") {
                    auto& sch = src_dist.channels;
                    constexpr int D = L::D;
                    const core::real_t* grad_mu_comps[3] = {};
                    for (int d = 0; d < D; ++d)
                        grad_mu_comps[d] = pf_coupling->grad_mu_data(d);
                    sch.bind_vector_in<dynamics::channel::GradMu<D>>(grad_mu_comps);
                }

                as_pdf_scheme(sim)->add_pre_collision_sweep(std::move(pf_coupling));
            });
        }

        OPENCAL_INFO("InteractionRegistry: PhaseField coupling registered (β=", beta,
                     ", κ=", kappa, ", ρ_A=", rho_A, ", ρ_B=", rho_B, ")");
    }

    OPENCAL_REGISTER_VALUE(interaction_registry(), std::string("Pseudopotential"),
                           InteractionHandler{&register_pseudopotential},
                           pseudopotential);

    OPENCAL_REGISTER_VALUE(interaction_registry(), std::string("Boussinesq"),
                           InteractionHandler{&register_boussinesq},
                           boussinesq);

    OPENCAL_REGISTER_VALUE(interaction_registry(), std::string("PhaseField"),
                           InteractionHandler{&register_phasefield},
                           phasefield);

} // namespace opencal
