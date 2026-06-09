#pragma once
// ============================================================================
//  boussinesq_thermal.hpp — BoussinesqThermalModel (N=2, thermal convection)
// ============================================================================

#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/io/logger.hpp>
#include <cmath>
#include <stdexcept>

namespace opencal {

template <typename FL, typename TL>
class BoussinesqThermalModel : public IPhysicsModel<FL> {
public:
    PhysicsModelSpec<FL> spec() const override {
        return {"BoussinesqThermal", "Boussinesq thermal convection (Rayleigh-Benard)",
                {2}};
    }

    void configure(cfg::View physics_view) override {
        Ra_ = 0;
        if (auto v = physics_view.lookup("Ra"))
            if (auto n = v->get_number()) Ra_ = *n;
        Pr_ = 0.71;
        if (auto v = physics_view.lookup("Pr"))
            if (auto n = v->get_number()) Pr_ = *n;
        T_hot_ = 1.0;
        if (auto v = physics_view.lookup("T_hot"))
            if (auto n = v->get_number()) T_hot_ = *n;
        T_cold_ = 0.0;
        if (auto v = physics_view.lookup("T_cold"))
            if (auto n = v->get_number()) T_cold_ = *n;

        if (Ra_ <= 0) throw std::runtime_error(
            "BoussinesqThermal: Physics.Ra is required and must be > 0");

        OPENCAL_INFO("BoussinesqThermal: Ra=", Ra_, " Pr=", Pr_,
                     " T_hot=", T_hot_, " T_cold=", T_cold_);
    }

    PhysicsSpec derive_physics(const GridSpec& grid) const override {
        PhysicsSpec ps;
        // Fixed tau for stability in Rayleigh-Benard
        double tau   = 0.55;
        double omega = 1.0 / tau;

        double nu    = FL::cs_sq * (tau - 0.5);
        double tau_T = 0.5 + (tau - 0.5) / Pr_;
        double alpha = TL::cs_sq * (tau_T - 0.5);

        double dT   = T_hot_ - T_cold_;
        double H_lb = static_cast<double>(grid.Ny);
        double g_beta = Ra_ * nu * alpha / (dT * H_lb * H_lb * H_lb);

        ps.tau   = static_cast<core::real_t>(tau);
        ps.omega = static_cast<core::real_t>(omega);
        ps.need_force_field = true;

        // Store derived values for init_fields and assemble
        tau_T_  = tau_T;
        omega_T_ = 1.0 / tau_T;
        g_beta_ = g_beta;
        T_ref_  = 0.5 * (T_hot_ + T_cold_);

        OPENCAL_INFO("tau=", tau, " tau_T=", tau_T,
                     " g_beta=", g_beta, " nu=", nu,
                     " alpha=", alpha);
        return ps;
    }

    void init_fields(
        SimulationAssembly<FL>& sim,
        const SimulationSpec<FL>& spec,
        const std::vector<preprocessing::ZoneDescriptor>& /*zones*/,
        const preprocessing::DistanceField* /*sdf*/) const override
    {
        auto& pdfs = sim.primary_pdf();
        auto num_nodes = spec.grid.num_nodes();
        core::Vector<core::real_t, FL::D> u{};

        // Fluid: uniform equilibrium
        for (core::Index i = 0; i < num_nodes; ++i)
            for (int q = 0; q < FL::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<FL>(q, core::RHO_0, u);
    }

    // ── N-distribution overrides ─────────────────────────────────────

    int num_distributions() const override { return 2; }

    LatticeTag distribution_tag(int i) const override {
        if (i == 0) return lattice_tag_of<FL>;
        if (i == 1) return lattice_tag_of<TL>;
        throw std::out_of_range("distribution_tag: index out of range");
    }

    std::string collision_type(int i) const override {
        if (i == 0) return "BGK";
        if (i == 1) return "ThermalBGK";
        throw std::out_of_range("collision_type: index out of range");
    }

    // ── Query interface ──────────────────────────────────────────────

    double tau_T()    const { return tau_T_; }
    double omega_T()  const { return omega_T_; }
    double g_beta()   const { return g_beta_; }
    double T_hot()    const { return T_hot_; }
    double T_cold()   const { return T_cold_; }
    double T_ref()    const { return T_ref_; }

    // ── Self-registration ────────────────────────────────────────────

    inline static const bool _registered = [] {
        return core::ComponentFactory<IPhysicsModel<FL>, cfg::View>
            ::instance().regist("BoussinesqThermal",
                [](cfg::View physics_view)
                    -> std::unique_ptr<IPhysicsModel<FL>> {
                    auto model = std::make_unique<BoussinesqThermalModel>();
                    model->configure(physics_view);
                    return model;
                });
    }();

private:
    double Ra_ = 0, Pr_ = 0.71;
    double T_hot_ = 1.0, T_cold_ = 0.0;
    mutable double tau_T_ = 0.55, omega_T_ = 1.0 / 0.55;
    mutable double g_beta_ = 0, T_ref_ = 0.5;
};

} // namespace opencal
