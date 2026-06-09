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
#include <cmath>
#include <stdexcept>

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
        u_lbm_ = 0.05;
        if (auto v = physics_view.lookup("LatticeVelocity"))
            if (auto n = v->get_number()) u_lbm_ = *n;

        // Reynolds number
        Re_ = 0;
        if (auto v = physics_view.lookup("Re"))
            if (auto n = v->get_number()) Re_ = *n;

        // Direct viscosity Nu (overrides Re)
        nu_direct_ = std::nullopt;
        if (auto v = physics_view.lookup("Nu"))
            if (auto n = v->get_number()) nu_direct_ = *n;

        // Characteristic length L0
        L0_ = std::nullopt;
        if (auto v = physics_view.lookup("L0"))
            if (auto n = v->get_number()) L0_ = *n;

        // Body force
        body_force_ = std::nullopt;
        if (auto v = physics_view.lookup("BodyForce")) {
            auto arr = v->array_view();
            if (arr && arr->size() >= Lattice::D) {
                core::Vector<core::real_t, 3> bf{};
                for (size_t j = 0; j < arr->size() && j < 3; ++j)
                    if (auto n = v->at(j)->get_number())
                        bf[j] = static_cast<core::real_t>(*n);
                body_force_ = bf;
            }
        }

        // Dynamics type
        dynamics_type_ = "BGK";
        if (auto v = physics_view.lookup("Dynamics"))
            if (auto s = v->get_string()) dynamics_type_ = *s;

        // SGS model
        sgs_type_.reset();
        if (auto v = physics_view.lookup("Sgs"))
            if (auto s = v->get_string(); s && !s->empty())
                sgs_type_ = *s;

        // Validate
        if (Re_ <= 0 && !nu_direct_)
            throw std::runtime_error(
                "IsothermalFlow: Physics.Re or Physics.Nu is required");
        if (u_lbm_ <= 0)
            throw std::runtime_error(
                "IsothermalFlow: Physics.LatticeVelocity must be > 0");
    }

    PhysicsSpec derive_physics(const GridSpec& grid) const override {
        PhysicsSpec ps;

        if (nu_direct_) {
            ps.tau   = static_cast<core::real_t>(3.0 * (*nu_direct_) + 0.5);
            ps.omega = static_cast<core::real_t>(1.0 / ps.tau);
        } else {
            // ── Characteristic length (lattice nodes) ──
            //
            //  1. YAML Physics.L0  — user-specified characteristic length.
            //     When dx ≈ 1.0  →  L0 is in lattice units.
            //     When dx ≠ 1.0  →  L0 is in physical units, convert to lattice.
            //
            //  2. Heuristic fallback  —  largest non-periodic domain dimension.
            //     Works for wall-bounded external flows (cavity, cylinder).
            //
            //  3. All periodic  →  error (must specify L0; domain size is not
            //     physically meaningful — e.g. TGV's Re is based on vortex size).
            double L_lb;
            if (L0_) {
                double dx = static_cast<double>(grid.dx[0]);
                L_lb = (std::abs(dx - 1.0) > 1e-6) ? (*L0_ / dx) : *L0_;
            } else {
                L_lb = 0.0;
                if (!grid.per_x) L_lb = std::max(L_lb, static_cast<double>(grid.Nx));
                if (!grid.per_y) L_lb = std::max(L_lb, static_cast<double>(grid.Ny));
                if constexpr (Lattice::D >= 3)
                    if (!grid.per_z) L_lb = std::max(L_lb, static_cast<double>(grid.Nz));
                if (L_lb <= 0.0)
                    throw std::runtime_error(
                        "IsothermalFlow: all dimensions are periodic — "
                        "specify Physics.L0 (characteristic length in lattice units)");
            }

            double nu_lb = u_lbm_ * L_lb / Re_;
            double tau   = 3.0 * nu_lb + 0.5;
            ps.tau   = static_cast<core::real_t>(tau);
            ps.omega = static_cast<core::real_t>(1.0 / tau);
        }

        if (body_force_) {
            ps.body_force    = body_force_;
            ps.need_force_field = true;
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
