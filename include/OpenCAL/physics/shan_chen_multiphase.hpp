#pragma once
// ============================================================================
//  shan_chen_multiphase.hpp — ShanChenMultiphaseModel (N=1, pseudopotential)
// ============================================================================

#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/pseudopotential.hpp>
#include <OpenCAL/io/logger.hpp>
#include <cmath>
#include <stdexcept>

namespace opencal {

template <typename Lattice>
class ShanChenMultiphaseModel : public IPhysicsModel<Lattice> {
public:
    PhysicsModelSpec<Lattice> spec() const override {
        return {"ShanChenMultiphase", "Shan-Chen pseudopotential multiphase flow",
                {2, 3}};
    }

    void configure(cfg::View physics_view) override {
        G_ = -5.0;
        if (auto v = physics_view.lookup("G"))
            if (auto n = v->get_number()) G_ = *n;

        gravity_ = -5e-6;
        if (auto v = physics_view.lookup("gravity"))
            if (auto n = v->get_number()) gravity_ = *n;

        rho_liquid_ = 1.8;
        if (auto v = physics_view.lookup("rho_l"))
            if (auto n = v->get_number()) rho_liquid_ = *n;

        rho_vapor_ = 0.2;
        if (auto v = physics_view.lookup("rho_v"))
            if (auto n = v->get_number()) rho_vapor_ = *n;

        eos_type_ = "ShanChen";
        if (auto v = physics_view.lookup("EOS"))
            if (auto s = v->get_string()) eos_type_ = *s;

        // Default tau for multiphase stability
        tau_ = 0.8;
        if (auto v = physics_view.lookup("tau"))
            if (auto n = v->get_number()) tau_ = *n;

        OPENCAL_INFO("ShanChenMultiphase: G=", G_, " gravity=", gravity_,
                     " rho_l=", rho_liquid_, " rho_v=", rho_vapor_,
                     " EOS=", eos_type_);
    }

    PhysicsSpec derive_physics(const GridSpec& /*grid*/) const override {
        PhysicsSpec ps;
        ps.tau   = static_cast<core::real_t>(tau_);
        ps.omega = static_cast<core::real_t>(1.0 / tau_);
        ps.need_force_field = true;

        // Precompute pseudopotentials for wall wetting
        auto eos = make_eos();
        psi_l_ = eos.psi(static_cast<core::real_t>(rho_liquid_));
        psi_v_ = eos.psi(static_cast<core::real_t>(rho_vapor_));
        wall_psi_ = 0.5 * (psi_l_ + psi_v_);

        return ps;
    }

    void init_fields(
        SimulationAssembly<Lattice>& sim,
        const SimulationSpec<Lattice>& spec,
        const std::vector<preprocessing::ZoneDescriptor>& /*zones*/,
        const preprocessing::DistanceField* /*sdf*/) const override
    {
        auto& pdfs = sim.primary_pdf();
        auto& macro = sim.macro;
        auto num_nodes = spec.grid.num_nodes();

        // Uniform initialisation — specific geometries (bubble, dam-break)
        // are handled in concrete init strategies or via zones/sdf.
        // Default: uniform vapour with slight perturbation at domain centre.
        core::Vector<core::real_t, Lattice::D> u{};
        for (core::Index i = 0; i < num_nodes; ++i) {
            core::real_t rho_init = static_cast<core::real_t>(rho_vapor_);
            for (int q = 0; q < Lattice::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<Lattice>(q, rho_init, u);
            macro.rho(i) = rho_init;
        }
    }

    // ── N-distribution overrides ─────────────────────────────────────

    bool has_interaction_force() const override { return true; }

    // ── Query interface ──────────────────────────────────────────────

    double G()           const { return G_; }
    double gravity()     const { return gravity_; }
    double rho_liquid()  const { return rho_liquid_; }
    double rho_vapor()   const { return rho_vapor_; }
    double tau()         const { return tau_; }
    core::real_t wall_psi() const { return wall_psi_; }
    const std::string& eos_type() const { return eos_type_; }

    /// Create an EOS instance from the configured type.
    dynamics::multiphase::ShanChenEOS make_eos() const {
        // Default: ShanChenEOS with unit reference density
        return dynamics::multiphase::ShanChenEOS(1.0);
    }

    // ── Self-registration ────────────────────────────────────────────

    inline static const bool _registered = [] {
        return core::ComponentFactory<IPhysicsModel<Lattice>, cfg::View>
            ::instance().regist("ShanChenMultiphase",
                [](cfg::View physics_view)
                    -> std::unique_ptr<IPhysicsModel<Lattice>> {
                    auto model = std::make_unique<ShanChenMultiphaseModel>();
                    model->configure(physics_view);
                    return model;
                });
    }();

private:
    double G_ = -5.0, gravity_ = -5e-6;
    double rho_liquid_ = 1.8, rho_vapor_ = 0.2;
    double tau_ = 0.8;
    std::string eos_type_ = "ShanChen";
    mutable core::real_t psi_l_ = 1.0, psi_v_ = 1.0, wall_psi_ = 1.0;
};

} // namespace opencal
