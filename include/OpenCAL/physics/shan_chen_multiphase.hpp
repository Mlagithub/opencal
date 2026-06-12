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
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/dynamics/relaxation/bgk.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/interaction_force.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/domain/indexing.hpp>

namespace opencal {

template <typename Lattice>
class ShanChenMultiphaseModel : public IPhysicsModel<Lattice> {
public:
    std::string_view name() const override { return "Pseudopotential"; }
    std::string_view description() const override { return "Pseudopotential multiphase flow"; }
    std::vector<int> supported_dimensions() const override { return {2, 3}; }

    void configure(cfg::View physics_view) override {
        G_ = core::get_val_or<double>(physics_view, "G", -5.0);
        gravity_ = core::get_val_or<double>(physics_view, "gravity", -5e-6);
        rho_liquid_ = core::get_val_or<double>(physics_view, "rho_l", 1.8);
        rho_vapor_ = core::get_val_or<double>(physics_view, "rho_v", 0.2);
        eos_type_ = core::get_val_or<std::string>(physics_view, "EOS", "ShanChen");
        tau_ = core::get_val_or<double>(physics_view, "tau", 0.8);

        if (eos_type_ != "ShanChen") {
            OPENCAL_WARN("ShanChenMultiphase: unsupported EOS type '", eos_type_,
                         "'; only 'ShanChen' is currently implemented. Falling back to ShanChenEOS.");
        }

        OPENCAL_INFO("ShanChenMultiphase: G=", G_, " gravity=", gravity_,
                     " rho_l=", rho_liquid_, " rho_v=", rho_vapor_,
                     " EOS=", eos_type_);
    }

    PhysicsSpec derive_physics(const GridSpec& /*grid*/) const override {
        PhysicsSpec ps;
        ps.tau   = static_cast<core::real_t>(tau_);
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

        core::Vector<core::real_t, Lattice::D> u{};

        const bool has_materials = !sim.material_ids.empty() && !sim.material_table.empty();

        for (core::Index i = 0; i < num_nodes; ++i) {
            core::real_t rho_init = static_cast<core::real_t>(rho_vapor_); // Default to vapor

            if (has_materials) {
                int16_t mat_id = sim.material_ids[i];
                if (mat_id >= 0 && static_cast<size_t>(mat_id) < sim.material_table.size()) {
                    if (sim.material_table[mat_id].density.has_value()) {
                        rho_init = *sim.material_table[mat_id].density;
                    }
                }
            }

            for (int q = 0; q < Lattice::Q; ++q) {
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<Lattice>(q, rho_init, u);
            }
            macro.rho(i) = rho_init;
        }
    }

    void assemble(SimulationAssembly<Lattice>& sim,
                  const SimulationSpec<Lattice>& spec) const override
    {
        ASSERT_ENSURE(sim.dynamics != nullptr, InvalidArgument, "dynamics",
                      "ShanChenMultiphase: expected a valid base dynamics");

        // Create ShanChenDynamics
        using EOS = dynamics::multiphase::ShanChenEOS;
        auto eos = make_eos();
        auto sc_dyn = std::make_shared<dynamics::multiphase::ShanChenDynamics<Lattice, EOS>>(
            sim.primary_pdf(), sim.macro, *sim.flag_field, sim.dynamics, eos, static_cast<core::real_t>(G_));

        sc_dyn->set_wall_psi(wall_psi_);
        sc_dyn->set_gravity(static_cast<core::real_t>(gravity_), 1);

        if (sim.force_field) {
            sc_dyn->set_force_field(&sim.force_field.value());
        }

        // Keep sc_dyn alive
        sim.additional_dynamics.push_back(sc_dyn);

        // Register PreCollisionSweep for Shan-Chen force calculation (Phase A)
        auto fluid = sim.index_lists->fluid();
        if (!fluid.empty()) {
            auto sc_sweep = std::make_shared<pipeline::PreCollisionSweep>(
                *sc_dyn, sim.index_lists, core::NodeFlag::FLUID);
            sim.scheduler->add_pre_collision_sweep(std::move(sc_sweep));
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
