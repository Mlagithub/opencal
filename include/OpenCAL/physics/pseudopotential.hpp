#pragma once
// ============================================================================
//  pseudopotential.hpp — PseudopotentialModel (pseudopotential multiphase)
// ============================================================================
//
//  Registered as "Pseudopotential" in ModelRegistry.

#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/pseudopotential.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/config_utils.hpp>

namespace opencal {

template <typename Lattice>
class PseudopotentialModel : public IPhysicsModel {
public:
    std::string_view name() const override { return "Pseudopotential"; }
    std::string_view description() const override { return "Pseudopotential multiphase flow"; }
    std::vector<int> supported_dimensions() const override { return {2, 3}; }

    void configure(cfg::View physics_view) override {
        G_ = core::get_val_or<double>(physics_view, "G", -5.0);
        gravity_ = core::get_val_or<double>(physics_view, "gravity", -5e-6);
        wall_psi_ = core::get_opt<double>(physics_view, "wall_psi");  // optional override
        eos_type_ = core::get_val_or<std::string>(physics_view, "EOS", "ShanChen");
        tau_ = core::get_val_or<double>(physics_view, "tau_multiphase", 0.8);

        if (eos_type_ != "ShanChen") {
            OPENCAL_WARN("PseudopotentialModel: unsupported EOS type '", eos_type_,
                         "'; only 'ShanChen' is currently implemented. Falling back to ShanChenEOS.");
        }

        OPENCAL_INFO("Pseudopotential: G=", G_, " gravity=", gravity_,
                     " rho_l=", rho_liquid_, " rho_v=", rho_vapor_,
                     " EOS=", eos_type_);
    }

    PhysicsSpec derive_physics(const GridSpec& /*grid*/) const override {
        PhysicsSpec ps;
        ps.tau = static_cast<core::real_t>(tau_);
        ps.need_force_field = true;

        auto eos = make_eos();
        psi_l_ = eos.psi(static_cast<core::real_t>(rho_liquid_));
        psi_v_ = eos.psi(static_cast<core::real_t>(rho_vapor_));
        if (!wall_psi_.has_value()) {
            wall_psi_ = static_cast<double>(0.5 * (psi_l_ + psi_v_));
        }

        return ps;
    }

    std::vector<DistributionSpec> distribution_specs() const override {
        return {{"fluid", lattice_tag_of<Lattice>, true/*macro*/, true/*force*/, {}, "BGK", tau_, rho_vapor_}};
    }

    std::vector<CouplingSpec> coupling_specs() const override {
        return {{"Pseudopotential", {0}, {0}, {
            {"G", G_}, {"gravity", gravity_}, {"wall_psi", static_cast<double>(wall_psi())},
            {"EOS", eos_type_}
        }}};
    }

    void init_fields(
        UntypedSimulationAssembly& sim,
        const SimulationSpec& spec,
        const std::vector<preprocessing::ZoneDescriptor>& /*zones*/,
        const preprocessing::DistanceField* /*sdf*/) const override
    {
        ASSERT_ENSURE(!sim.distributions.empty(), InvalidArgument, "distributions",
            "Pseudopotential: no distributions in assembly");
        auto& d = sim.distributions[0];
        auto& pdfs = d.pdf_view<Lattice>();
        auto& macro = *d.macro_view;
        auto num_nodes = spec.grid.num_nodes();

        const bool has_materials = !sim.material_ids.empty() && !sim.material_table.empty();
        core::Vector<core::real_t, Lattice::D> u{};

        for (core::Index i = 0; i < num_nodes; ++i) {
            core::real_t rho_init = static_cast<core::real_t>(rho_vapor_);
            if (has_materials) {
                int16_t mat_id = sim.material_ids[i];
                if (mat_id >= 0 && static_cast<size_t>(mat_id) < sim.material_table.size()) {
                    if (sim.material_table[mat_id].density.has_value()) {
                        rho_init = *sim.material_table[mat_id].density;
                    }
                }
            }
            for (int q = 0; q < Lattice::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<Lattice>(q, rho_init, u);
            macro.rho(i) = rho_init;
        }
    }

    // assemble() — no override needed; InteractionRegistry handles it

    double G() const { return G_; }
    double gravity() const { return gravity_; }
    double rho_liquid() const { return rho_liquid_; }
    double rho_vapor() const { return rho_vapor_; }
    core::real_t wall_psi() const { return wall_psi_.value_or(0.5); }

    dynamics::multiphase::ShanChenEOS make_eos() const {
        return dynamics::multiphase::ShanChenEOS(1.0);
    }

private:
    double G_ = -5.0, gravity_ = -5e-6;
    double rho_liquid_ = 1.8, rho_vapor_ = 0.2;
    double tau_ = 0.8;
    std::string eos_type_ = "ShanChen";
    mutable core::real_t psi_l_ = 1.0, psi_v_ = 1.0;
    mutable std::optional<double> wall_psi_;

    // ── Self-registration via ModelRegistry (key: "Pseudopotential") ──
    template <typename L>
    inline static const bool _reg = [] {
        if constexpr (L::D >= 2 && L::D <= 3 && L::Q >= 9) {
            ModelRegistry::instance().regist("Pseudopotential", lattice_tag_of<L>,
                [](cfg::View v) -> std::unique_ptr<IPhysicsModel> {
                    auto m = std::make_unique<PseudopotentialModel<L>>();
                    m->configure(v);
                    return m;
                });
        }
        return true;
    }();
};

template const bool PseudopotentialModel<core::lattice::D2Q9>::_reg<core::lattice::D2Q9>;
template const bool PseudopotentialModel<core::lattice::D3Q19>::_reg<core::lattice::D3Q19>;
template const bool PseudopotentialModel<core::lattice::D3Q27>::_reg<core::lattice::D3Q27>;

} // namespace opencal
