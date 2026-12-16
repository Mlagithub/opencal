#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/interfaces/ISweepHost.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/shan_chen_force_sweep.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/eos.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/boussinesq_coupling.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/phase_field_coupling.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

namespace opencal {
namespace {

template <class... Ts>
struct overloaded : Ts... {
    using Ts::operator()...;
};
template <class... Ts>
overloaded(Ts...) -> overloaded<Ts...>;

/// Register a pre-collision sweep through the host, failing loudly on refusal.
void add_pre_collision_sweep(ISweepHost& host,
                             std::shared_ptr<core::ISweep> sweep)
{
    if (host.add_sweep(SweepPhase::PreCollision, std::move(sweep)))
        return;
    OPENCAL_ERROR(
        "Coupling: scheme rejected pre-collision sweep registration");
    ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                  "scheme rejected pre-collision sweep registration");
}

void apply_pseudopotential(SimulationAssembly::BlockState& blk,
                           ISweepHost& sweep_host,
                           const PseudopotentialCoupling& spec)
{
    using namespace dynamics::multiphase;

    const int idx = spec.target;
    if (idx < 0 || idx >= static_cast<int>(blk.distributions.size())) {
        OPENCAL_ERROR("Coupling: Pseudopotential target index out of bounds");
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                      "Target index out of bounds");
        return;
    }

    auto& d = blk.distributions[idx];
    if (!d.has_macro_fields)
        return;

    dispatch_by_lattice(d.lattice_tag, [&](auto lat) {
        using L = typename decltype(lat)::type;
        if (!d.engine)
            return;
        if (!d.force_view) {
            OPENCAL_ERROR("Coupling: Pseudopotential target has no force field");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                          "Pseudopotential target has no force field");
            return;
        }

        auto& pdfs = d.pdf_view<L>();
        auto* pdf_scheme =
            dynamic_cast<opencal::scheme::IPdfScheme*>(d.engine.get());
        if (!pdf_scheme) {
            OPENCAL_ERROR(
                "Coupling: Pseudopotential target is not a PDF scheme");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                          "Pseudopotential target is not a PDF scheme");
            return;
        }
        // The scheme reads ForceView during collision; the sweep below
        // writes it in Phase A.
        pdf_scheme->set_force_field(&d.force_view.value());

        auto fluid = blk.index_lists->fluid();
        if (!fluid.empty()) {
            auto sweep = std::make_shared<ShanChenForceSweep<L, ShanChenEOS>>(
                pdfs, *d.macro_view, *blk.flag_field, *d.force_view,
                ShanChenEOS(1.0), static_cast<core::real_t>(spec.G),
                static_cast<core::real_t>(spec.wall_psi),
                static_cast<core::real_t>(spec.gravity), 1,
                core::span<const core::Index>(fluid.data(), fluid.size()));
            add_pre_collision_sweep(sweep_host, std::move(sweep));
        }
    });
}

void apply_boussinesq(SimulationAssembly::BlockState& blk,
                      ISweepHost& sweep_host,
                      const BoussinesqCoupling& spec)
{
    const int src_idx = spec.source;
    const int tgt_idx = spec.target;
    if (src_idx < 0 || tgt_idx < 0 ||
        src_idx >= static_cast<int>(blk.distributions.size()) ||
        tgt_idx >= static_cast<int>(blk.distributions.size())) {
        OPENCAL_ERROR(
            "Coupling: Boussinesq source/target index out of bounds");
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                      "Source/target index out of bounds");
        return;
    }

    auto& src_dist = blk.distributions[src_idx];
    auto& tgt_dist = blk.distributions[tgt_idx];

    auto it_T = src_dist.scalar_views.find("temperature");
    if (it_T == src_dist.scalar_views.end()) {
        OPENCAL_ERROR(
            "Coupling: Boussinesq source has no 'temperature' scalar field");
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                      "Source has no temperature scalar field");
        return;
    }
    if (!tgt_dist.force_view) {
        OPENCAL_ERROR("Coupling: Boussinesq target has no force field");
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                      "Target has no force field");
        return;
    }

    auto fluid = blk.index_lists->fluid();
    if (!fluid.empty()) {
        auto bf = std::make_shared<dynamics::thermal::BoussinesqForce>(
            it_T->second, *tgt_dist.force_view,
            core::span<const core::Index>(fluid.data(), fluid.size()),
            static_cast<core::real_t>(spec.g_beta),
            static_cast<core::real_t>(spec.T_ref), spec.gravity_dir);
        add_pre_collision_sweep(sweep_host, std::move(bf));
    }
}

void apply_phasefield(SimulationAssembly::BlockState& blk,
                      ISweepHost& sweep_host,
                      const PhaseFieldCoupling& spec)
{
    const int src_idx = spec.source;
    const int tgt_idx = spec.target;
    if (src_idx < 0 || tgt_idx < 0 ||
        src_idx >= static_cast<int>(blk.distributions.size()) ||
        tgt_idx >= static_cast<int>(blk.distributions.size())) {
        OPENCAL_ERROR(
            "Coupling: PhaseField source/target index out of bounds");
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                      "Source/target index out of bounds");
        return;
    }

    auto& src_dist = blk.distributions[src_idx];
    auto& tgt_dist = blk.distributions[tgt_idx];

    auto it_phi = src_dist.scalar_views.find("order_parameter");
    if (it_phi == src_dist.scalar_views.end()) {
        OPENCAL_ERROR(
            "Coupling: PhaseField source has no 'order_parameter' field");
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                      "Source has no order_parameter scalar field");
        return;
    }
    if (!src_dist.force_view) {
        OPENCAL_ERROR("Coupling: PhaseField source has no force field");
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                      "Source has no force field");
        return;
    }
    if (!tgt_dist.force_view) {
        OPENCAL_ERROR(
            "Coupling: PhaseField target (fluid) has no force field");
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                      "Target has no force field");
        return;
    }
    if (!tgt_dist.has_macro_fields) {
        OPENCAL_ERROR(
            "Coupling: PhaseField target (fluid) has no macro fields");
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                      "Target has no macro fields");
        return;
    }

    auto fluid = blk.index_lists->fluid();
    if (!fluid.empty()) {
        dispatch_by_lattice(tgt_dist.lattice_tag, [&](auto lat) {
            using L = typename decltype(lat)::type;

            using ChemPot = dynamics::phase_field::ChemicalPotential<L>;
            ChemPot chem(static_cast<core::real_t>(spec.beta),
                         static_cast<core::real_t>(spec.kappa),
                         static_cast<core::real_t>(spec.phi_A),
                         static_cast<core::real_t>(spec.phi_B));

            using PFC = dynamics::phase_field::PhaseFieldCoupling<L>;
            auto pf_coupling = std::make_shared<PFC>(
                it_phi->second,        // order_parameter ScalarView
                *src_dist.force_view,  // phase_field ForceView (output: μ)
                *tgt_dist.macro_view,  // fluid MacroView (output: ρ(φ))
                *tgt_dist.force_view,  // fluid ForceView (output: F_s)
                core::span<const core::Index>(fluid.data(), fluid.size()),
                chem, static_cast<core::real_t>(spec.rho_A),
                static_cast<core::real_t>(spec.rho_B),
                static_cast<core::real_t>(spec.phi_A),
                static_cast<core::real_t>(spec.phi_B), spec.gravity,
                static_cast<core::real_t>(spec.mobility),
                spec.consistent_flux, spec.equation);

            if (spec.consistent_flux) {
                auto& ch = tgt_dist.channels;
                constexpr int D = L::D;

                const core::real_t* m_phi_c_comps[3] = {};
                for (int d = 0; d < D; ++d)
                    m_phi_c_comps[d] = pf_coupling->m_phi_c_data(d);
                ch.bind_vector_in<dynamics::channel::MPhiC<D>>(
                    m_phi_c_comps);

                const core::real_t* grad_rho_comps[3] = {};
                for (int d = 0; d < D; ++d)
                    grad_rho_comps[d] = pf_coupling->grad_rho_data(d);
                ch.bind_vector_in<dynamics::channel::GradRho<D>>(
                    grad_rho_comps);
            }

            if (spec.equation == "CahnHilliard") {
                auto& sch = src_dist.channels;
                constexpr int D = L::D;
                const core::real_t* grad_mu_comps[3] = {};
                for (int d = 0; d < D; ++d)
                    grad_mu_comps[d] = pf_coupling->grad_mu_data(d);
                sch.bind_vector_in<dynamics::channel::GradMu<D>>(
                    grad_mu_comps);
            }

            add_pre_collision_sweep(sweep_host, std::move(pf_coupling));
        });
    }

    OPENCAL_INFO("Coupling: PhaseField registered (β=", spec.beta,
                 ", κ=", spec.kappa, ", ρ_A=", spec.rho_A,
                 ", ρ_B=", spec.rho_B, ")");
}

} // namespace

void apply_interactions(SimulationAssembly& sim,
                        ISweepHost& sweep_host,
                        const std::vector<CouplingSpec>& couplings)
{
    // 耦合是块内的相互作用（源/目标都是同一块的分布），逐块注册。
    for (auto& blk : sim.blocks) {
        for (const auto& coupling : couplings) {
            std::visit(overloaded{
                           [&](const PseudopotentialCoupling& spec) {
                               apply_pseudopotential(blk, sweep_host, spec);
                           },
                           [&](const BoussinesqCoupling& spec) {
                               apply_boussinesq(blk, sweep_host, spec);
                           },
                           [&](const PhaseFieldCoupling& spec) {
                               apply_phasefield(blk, sweep_host, spec);
                           },
                       },
                       coupling);
        }
    }
}

} // namespace opencal
