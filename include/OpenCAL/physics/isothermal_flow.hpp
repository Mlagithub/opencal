#pragma once
// ============================================================================
//  isothermal_flow.hpp — IsothermalFlowModel (weakly compressible, N=1)
// ============================================================================

#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/assert_policy.hpp>

namespace opencal {

template <typename Lattice>
class IsothermalFlowModel : public IPhysicsModel {
public:
    std::string_view name() const override { return "IsothermalFlow"; }
    std::string_view description() const override { return "Weakly compressible isothermal flow"; }
    std::vector<int> supported_dimensions() const override { return {2, 3}; }

    void configure(cfg::View physics_view) override {
        u_lbm_ = core::get_val_or<double>(physics_view, "LatticeVelocity", 0.05);
        Re_ = core::get_val_or<double>(physics_view, "Re", 0.0);
        nu_direct_ = core::get_opt<double>(physics_view, "Nu");
        L0_ = core::get_opt<double>(physics_view, "L0");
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
        dynamics_type_ = core::get_val_or<std::string>(physics_view, "Dynamics", "BGK");
        sgs_type_ = core::get_opt<std::string>(physics_view, "Sgs");

        ASSERT_ENSURE(Re_ > 0 || nu_direct_.has_value(), ConfigValidationFailed, "Physics.Re",
                "IsothermalFlow: Physics.Re or Physics.Nu is required");
        ASSERT_ENSURE(u_lbm_ > 0, ConfigValidationFailed, "Physics.LatticeVelocity",
                "IsothermalFlow: Physics.LatticeVelocity must be > 0");
    }

    PhysicsSpec derive_physics(const GridSpec& grid) const override {
        PhysicsSpec ps;
        if (nu_direct_) {
            derived_tau_ = 3.0 * (*nu_direct_) + 0.5;
            ps.tau = static_cast<core::real_t>(derived_tau_);
            OPENCAL_INFO("IsothermalFlow: nu_direct=", *nu_direct_, " tau=", ps.tau);
        } else {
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
                        "IsothermalFlow: all dimensions are periodic — specify Physics.L0");
            }
            double nu_lb = u_lbm_ * L_lb / Re_;
            double tau   = 3.0 * nu_lb + 0.5;
            derived_tau_ = tau;
            ps.tau   = static_cast<core::real_t>(tau);
            ps.L_lb  = L_lb;
            ps.Re    = Re_;
            ps.u_lbm = u_lbm_;
            OPENCAL_INFO("IsothermalFlow: L_lb=", L_lb, " Re=", Re_,
                         " u_lbm=", u_lbm_, " nu_lb=", nu_lb, " tau=", tau);
        }
        if (body_force_) ps.body_force = body_force_;
        return ps;
    }

    std::vector<DistributionSpec> distribution_specs() const override {
        std::string ct = sgs_type_ && *sgs_type_ != "None" ? *sgs_type_ : dynamics_type_;
        return {{"fluid", lattice_tag_of<Lattice>, true/*macro*/, false/*force*/, {}, ct, tau_(), 1.0}};
    }

    void set_L0(double val) override { L0_ = val; }

    void init_fields(
        UntypedSimulationAssembly& sim,
        const SimulationSpec& spec,
        const std::vector<preprocessing::ZoneDescriptor>& /*zones*/,
        const preprocessing::DistanceField* /*sdf*/) const override
    {
        ASSERT_ENSURE(!sim.distributions.empty(), InvalidArgument, "distributions",
            "IsothermalFlow: no distributions in assembly");
        auto& d = sim.distributions[0];
        auto& pdfs = d.pdf_view<Lattice>();
        auto num_nodes = spec.grid.num_nodes();
        core::Vector<core::real_t, Lattice::D> u{};
        for (core::Index i = 0; i < num_nodes; ++i)
            for (int q = 0; q < Lattice::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<Lattice>(q, core::RHO_0, u);
    }

private:
    double tau_() const { return derived_tau_; }

    double u_lbm_ = 0.05, Re_ = 0;
    mutable double derived_tau_ = 0.58;
    std::optional<double> nu_direct_, L0_;
    std::optional<core::Vector<core::real_t, 3>> body_force_;
    std::string dynamics_type_ = "BGK";
    std::optional<std::string> sgs_type_;

    // ── Self-registration via ModelRegistry ────────────────────────
    template <typename L>
    inline static const bool _reg = [] {
        if constexpr (L::D >= 2 && L::D <= 3 && L::Q >= 9) {
            ModelRegistry::instance().regist("IsothermalFlow", lattice_tag_of<L>,
                [](cfg::View v) -> std::unique_ptr<IPhysicsModel> {
                    auto m = std::make_unique<IsothermalFlowModel<L>>();
                    m->configure(v);
                    return m;
                });
        }
        return true;
    }();
};

// Explicit instantiation for common lattices
template const bool IsothermalFlowModel<core::lattice::D2Q9>::_reg<core::lattice::D2Q9>;
template const bool IsothermalFlowModel<core::lattice::D3Q19>::_reg<core::lattice::D3Q19>;

} // namespace opencal
