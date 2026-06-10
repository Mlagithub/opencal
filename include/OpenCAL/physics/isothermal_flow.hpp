#pragma once
// ============================================================================
//  isothermal_flow.hpp — IsothermalFlowModel (weakly compressible, N=1)
// ============================================================================
//
//  Covers all 7 isothermal examples with a single class:
//    cavity_2d, cylinder_2d, poiseuille_2d, taylor_green_2d,
//    cylinder_3d_turb, cylinder_2d_ibb
//
//  Differences between these examples are purely data (L_lb, SGS, body force)
//  — no subclassing needed.

#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation.hpp>  // SimulationAssembly, SimulationSpec (full types)
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/constants.hpp>       // RHO_0
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <cmath>

namespace opencal {

template <typename Lattice>
class IsothermalFlowModel : public IPhysicsModel<Lattice> {
public:
    // ── IPhysicsModel overrides ────────────────────────────────────────

    PhysicsModelSpec<Lattice> spec() const override {
        return {"IsothermalFlow", "Weakly compressible isothermal flow",
                {2, 3}};
    }

    void configure(cfg::View physics_view) override {
        // LatticeVelocity (default 0.05)
        u_lbm_ = core::get_val_or<double>(physics_view, "LatticeVelocity", 0.05);

        // Reynolds number
        Re_ = core::get_val_or<double>(physics_view, "Re", 0.0);

        // Direct viscosity Nu (overrides Re)
        nu_direct_ = core::get_opt<double>(physics_view, "Nu");

        // Characteristic length L0
        L0_ = core::get_opt<double>(physics_view, "L0");

        // Body force
        body_force_ = std::nullopt;
        if (auto v = physics_view.lookup("BodyForce")) {
            auto arr = v.value().array_view();
            if (arr && arr->size() >= Lattice::D) {
                core::Vector<core::real_t, 3> bf{};
                for (size_t j = 0; j < arr->size() && j < 3; ++j) {
                    auto child = v.value().at(j);
                    if (child) bf[j] = core::get_val_or<core::real_t>(child.value(), 0.0f);
                }
                body_force_ = bf;
            }
        }

        // Dynamics type
        dynamics_type_ = core::get_val_or<std::string>(physics_view, "Dynamics", "BGK");

        // SGS model
        sgs_type_ = core::get_opt<std::string>(physics_view, "Sgs");

        // Validate
        ASSERT_ENSURE(Re_ > 0 || nu_direct_.has_value(), ConfigValidationFailed, "Physics.Re",
                "IsothermalFlow: Physics.Re or Physics.Nu is required");
        ASSERT_ENSURE(u_lbm_ > 0, ConfigValidationFailed, "Physics.LatticeVelocity",
                "IsothermalFlow: Physics.LatticeVelocity must be > 0");
    }

    PhysicsSpec derive_physics(const GridSpec& grid) const override {
        PhysicsSpec ps;

        if (nu_direct_) {
            ps.tau   = static_cast<core::real_t>(3.0 * (*nu_direct_) + 0.5);
            ps.omega = static_cast<core::real_t>(1.0 / ps.tau);
            ps.L_lb  = 0;  // not applicable when Nu is direct
            ps.Re    = 0;
            ps.u_lbm = 0;
            OPENCAL_INFO("IsothermalFlow: nu_direct=", *nu_direct_,
                         " tau=", ps.tau, " omega=", ps.omega);
        } else {
            // Characteristic length in lattice units.
            // Dx = L0 / Resolution  ⇒  L_lb = L0 / Dx = Resolution.
            // When L0 is set, use Resolution = L0/Dx directly from grid.
            // When L0 is not set, fall back to max non-periodic domain dimension.
            double L_lb;
            if (L0_) {
                double dx = static_cast<double>(grid.dx[0]);
                L_lb = *L0_ / dx;
            } else {
                L_lb = 0.0;
                if (!grid.per_x) L_lb = std::max(L_lb, static_cast<double>(grid.Nx));
                if (!grid.per_y) L_lb = std::max(L_lb, static_cast<double>(grid.Ny));
                if constexpr (Lattice::D >= 3)
                    if (!grid.per_z) L_lb = std::max(L_lb, static_cast<double>(grid.Nz));
                ASSERT_ENSURE(L_lb > 0.0, ConfigValidationFailed, "Physics.L0",
                        "IsothermalFlow: all dimensions are periodic — "
                        "specify Physics.L0 (characteristic length in lattice units)");
            }

            double nu_lb = u_lbm_ * L_lb / Re_;
            double tau   = 3.0 * nu_lb + 0.5;
            ps.tau   = static_cast<core::real_t>(tau);
            ps.omega = static_cast<core::real_t>(1.0 / tau);
            ps.L_lb  = L_lb;
            ps.Re    = Re_;
            ps.u_lbm = u_lbm_;

            OPENCAL_INFO("IsothermalFlow: L_lb=", L_lb, " Re=", Re_,
                         " u_lbm=", u_lbm_, " nu_lb=", nu_lb,
                         " tau=", tau, " omega=", ps.omega);
        }

        if (body_force_) {
            ps.body_force    = body_force_;
        }
        return ps;
    }

    void init_fields(
        SimulationAssembly<Lattice>& sim,
        const SimulationSpec<Lattice>& spec,
        const std::vector<preprocessing::ZoneDescriptor>& /*zones*/,
        const preprocessing::DistanceField* /*sdf*/) const override
    {
        auto& pdfs = sim.primary_pdf();
        auto num_nodes = spec.grid.num_nodes();
        core::Vector<core::real_t, Lattice::D> u{};
        for (core::Index i = 0; i < num_nodes; ++i)
            for (int q = 0; q < Lattice::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<Lattice>(q, core::RHO_0, u);
    }

    // ── Query interface (for SimulationBuilder) ─────────────────────────

    const std::string& dynamics_type() const { return dynamics_type_; }
    const std::optional<std::string>& sgs_type() const { return sgs_type_; }
    const std::optional<core::Vector<core::real_t, 3>>& body_force() const { return body_force_; }

    /// Override L0 (called when L0 is auto-detected from geometry).
    void set_L0(double val) override { L0_ = val; }

    /// Compose collision type from Dynamics + Sgs.
    /// When Sgs is set (Smagorinsky / WALE), the SGS type replaces the base
    /// dynamics because SmagorinskyDynamics / WaleDynamics are registered as
    /// standalone IDynamics types that internally use BGK collision with SGS
    /// eddy-viscosity correction.
    std::string collision_type(int i) const override {
        (void)i;
        if (sgs_type_ && *sgs_type_ != "None")
            return *sgs_type_;
        return dynamics_type_;
    }

    // ── Self-registration ───────────────────────────────────────────────

    inline static const bool _registered = [] {
        return core::ComponentFactory<IPhysicsModel<Lattice>, cfg::View>
            ::instance().regist("IsothermalFlow",
                [](cfg::View physics_view)
                    -> std::unique_ptr<IPhysicsModel<Lattice>> {
                    auto model = std::make_unique<IsothermalFlowModel>();
                    model->configure(physics_view);
                    return model;
                });
    }();

private:
    double u_lbm_ = 0.05;
    double Re_ = 0;
    std::optional<double> nu_direct_;
    std::optional<double> L0_;
    std::optional<core::Vector<core::real_t, 3>> body_force_;
    std::string dynamics_type_ = "BGK";
    std::optional<std::string> sgs_type_;
};

} // namespace opencal
