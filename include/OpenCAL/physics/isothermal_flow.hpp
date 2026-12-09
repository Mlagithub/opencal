#pragma once
// ============================================================================
//  isothermal_flow.hpp — IsothermalFlowModel (weakly compressible, N=1)
// ============================================================================

#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <algorithm>

namespace opencal
{

    template <typename Lattice>
    class IsothermalFlowModel : public IPhysicsModel
    {
    public:
        std::string_view name() const override { return "IsothermalFlow"; }
        std::string_view description() const override { return "Weakly compressible isothermal flow"; }
        std::vector<int> supported_dimensions() const override { return {2, 3}; }

        void configure(cfg::View full_config) override
        {
            auto phys = full_config.subobj("Physics");
            cfg::View pv = phys ? *phys : full_config;

            u_lbm_ = core::get_val_or<double>(pv, "LatticeVelocity", 0.05);
            Re_ = core::get_val_or<double>(pv, "Re", 0.0);
            nu_direct_ = core::get_opt<double>(pv, "Nu");
            L0_ = core::get_opt<double>(pv, "L0");
            body_force_ = std::nullopt;
            if (auto v = pv.lookup("BodyForce"))
            {
                auto arr = v.value().array_view();
                if (arr && arr->size() >= Lattice::D)
                {
                    core::Vector<core::real_t, 3> bf{};
                    for (size_t j = 0; j < arr->size() && j < 3; ++j)
                    {
                        auto child = v.value().at(j);
                        if (child)
                            bf[j] = core::get_val_or<core::real_t>(child.value(), 0.0f);
                    }
                    body_force_ = bf;
                }
            }
            dynamics_type_ = core::get_val_or<std::string>(pv, "Dynamics", "BGK");
            const std::string representation =
                core::get_val_or<std::string>(pv, "Representation", "Pdf");
            representation_ = representation == "Moment"
                                  ? RepresentationKind::Moment
                                  : RepresentationKind::Pdf;
            sgs_type_ = core::get_opt<std::string>(pv, "Sgs");
            if (sgs_type_ && *sgs_type_ != "None") {
                if (*sgs_type_ == "Smagorinsky") {
                    sgs_cs_ = core::get_val_or<double>(pv, "SmagorinskyCs", 0.1);
                } else if (*sgs_type_ == "Wale") {
                    sgs_cw_ = core::get_val_or<double>(pv, "WaleCw", 0.5);
                }
            }

            ASSERT_ENSURE(Re_ > 0 || nu_direct_.has_value(), ConfigValidationFailed, "Physics.Re",
                          "IsothermalFlow: Physics.Re or Physics.Nu is required");
            ASSERT_ENSURE(u_lbm_ > 0, ConfigValidationFailed, "Physics.LatticeVelocity",
                          "IsothermalFlow: Physics.LatticeVelocity must be > 0");
        }

        cfg::View physics_config() const override { return physics_config_; }
        LatticeTag primary_lattice() const override { return lattice_tag_of<Lattice>; }

        ModelDefinition definition() const override
        {
            BlockDefinition block{"fluid", BlockKind::Fluid,
                                  lattice_tag_of<Lattice>, {}, false, true,
                                  dynamics_type_};
            block.representation = representation_;
            return {"IsothermalFlow", {block}};
        }

        std::optional<TransportCoefficients> transport(
            const Config &spec) const override
        {
            const double dx = spec.grid.dx[0] > 0 ? spec.grid.dx[0] : 1.0;

            double nu = 0.0;
            if (nu_direct_)
            {
                // The distribution path takes Physics.Nu in lattice units; the
                // moment path documents it in physical units and converts here.
                nu = representation_ == RepresentationKind::Moment
                         ? *nu_direct_ / (dx * dx)
                         : *nu_direct_;
            }
            else
            {
                double L_lb = 0.0;
                if (representation_ == RepresentationKind::Moment)
                {
                    // The moment path measures Re against the perturbation
                    // wavelength N/(2*pi) in lattice units.
                    constexpr double kPi = 3.14159265358979323846;
                    L_lb = static_cast<double>(spec.grid.Nx) / (2.0 * kPi);
                }
                else if (L0_)
                {
                    L_lb = *L0_ / dx;
                }
                else
                {
                    if (!spec.grid.per_x) L_lb = std::max(L_lb, static_cast<double>(spec.grid.Nx));
                    if (!spec.grid.per_y) L_lb = std::max(L_lb, static_cast<double>(spec.grid.Ny));
                    if constexpr (Lattice::D >= 3)
                        if (!spec.grid.per_z) L_lb = std::max(L_lb, static_cast<double>(spec.grid.Nz));
                }
                ASSERT_ENSURE(L_lb > 0.0, ConfigValidationFailed, "Physics.L0",
                              "all dimensions are periodic — specify Physics.L0");
                nu = u_lbm_ * L_lb / Re_;
            }

            return TransportCoefficients{static_cast<core::real_t>(nu)};
        }

        void initialize_fields(
            SimulationAssembly &sim,
            const pipeline::BlockMap &blocks,
            const Config &spec,
            const std::vector<preprocessing::ZoneDescriptor> & /*zones*/,
            const preprocessing::DistanceField * /*sdf*/) const override
        {
            // A moment block is allocated and advanced by the moment runner;
            // the PDF initialisation below would address storage that does not
            // exist for this representation.
            if (representation_ == RepresentationKind::Moment)
                return;

            // Derive tau through the model's transport accessor so the PDF and
            // moment paths share one physics equation.
            const auto coefficients = transport(spec);
            ASSERT_ENSURE(coefficients.has_value(), ConfigValidationFailed,
                          "Physics.Re", "IsothermalFlow: transport is undefined");
            const double tau_val = static_cast<double>(coefficients->tau());

            std::string ct = sgs_type_ && *sgs_type_ != "None" ? *sgs_type_ : dynamics_type_;
            auto& d = *blocks.at("fluid");
            d.tau = static_cast<core::real_t>(tau_val);
            d.collision_type = ct;

            auto& pdfs = d.pdf_view<Lattice>();
            core::Index num_nodes = spec.grid.num_nodes();
            core::Vector<core::real_t, Lattice::D> u{};
            core::real_t feq[Lattice::Q];
            for (int q = 0; q < Lattice::Q; ++q)
                feq[q] = dynamics::compute_feq<Lattice>(q, core::RHO_0, u);

            core::real_t* const base = pdfs.data();
            const core::Index QN = static_cast<core::Index>(Lattice::Q) * num_nodes;
            for (int q = 0; q < Lattice::Q; ++q) {
                std::fill_n(base + 0 * QN + q * num_nodes, num_nodes, feq[q]);
                std::fill_n(base + 1 * QN + q * num_nodes, num_nodes, feq[q]);
            }
        }

    private:
        cfg::View physics_config_{nullptr};
        double u_lbm_ = 0.05, Re_ = 0;
        std::optional<double> nu_direct_, L0_;
        std::optional<core::Vector<core::real_t, 3>> body_force_;
        std::string dynamics_type_ = "BGK";
        RepresentationKind representation_ = RepresentationKind::Pdf;
        std::optional<std::string> sgs_type_;
        std::optional<double> sgs_cs_;   // Smagorinsky constant (from YAML)
        std::optional<double> sgs_cw_;   // WALE constant (from YAML)
    };

    // ── Self-registration ────────────────────────────────────────────────
    OPENCAL_REGISTER_BUILDER(
        ModelRegistry::instance(),
        (ModelKey{"IsothermalFlow", LatticeTag::D2Q9}),
        (make_model<IsothermalFlowModel<core::lattice::D2Q9>>), iso_d2q9);
    OPENCAL_REGISTER_BUILDER(
        ModelRegistry::instance(),
        (ModelKey{"IsothermalFlow", LatticeTag::D3Q19}),
        (make_model<IsothermalFlowModel<core::lattice::D3Q19>>), iso_d3q19);
    OPENCAL_REGISTER_BUILDER(
        ModelRegistry::instance(),
        (ModelKey{"IsothermalFlow", LatticeTag::D3Q27}),
        (make_model<IsothermalFlowModel<core::lattice::D3Q27>>), iso_d3q27);

} // namespace opencal
