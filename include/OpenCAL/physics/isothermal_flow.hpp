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
            // Keep the Physics view alive: the collision operator reads body
            // force and SGS constants from it during cold-path configuration.
            physics_config_ = pv;
        }

        cfg::View physics_config() const override
        {
            return physics_config_ ? *physics_config_ : cfg::View{nullptr};
        }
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
            // Both representations consume one cold-path scaling.  Physics.Re
            // is the only viscosity input; nu and tau are derived in
            // Config::units.
            const core::UnitSystem &units = spec.units;

            ASSERT_ENSURE(units.resolved(), ConfigValidationFailed,
                          "Physics.Re",
                          "IsothermalFlow: Physics.Re (with Physics.ReLength or "
                          "Physics.L0) is required");

            return TransportCoefficients{static_cast<core::real_t>(units.nu_lat)};
        }

        void initialize_fields(
            SimulationAssembly::BlockState & /*block*/,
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

            auto& d = *blocks.at("fluid");
            d.tau = static_cast<core::real_t>(tau_val);
            d.collision_type = dynamics_type_;

            auto& pdfs = d.pdf_view<Lattice>();
            // 用分布自己的节点数，而不是全局网格：MPI 分解后每个 rank 只持有
            // 自己那块（含 halo），按全局尺寸填充会写到缓冲之外。
            const core::Index num_nodes = pdfs.num_nodes();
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
        std::optional<cfg::View> physics_config_;
        std::optional<core::Vector<core::real_t, 3>> body_force_;
        std::string dynamics_type_ = "BGK";
        RepresentationKind representation_ = RepresentationKind::Pdf;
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
