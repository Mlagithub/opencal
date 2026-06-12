#pragma once
// ============================================================================
//  boussinesq_thermal.hpp — Boussinesq Thermal Convection Model
// ============================================================================
//
//  Uses the Material infrastructure for per-zone temperature assignment.
//  Zone temperatures come from the Zone YAML "temperature" field (or the
//  YAML Materials section, once ConfigWeave supports key enumeration).
//
//  Supports arbitrary numbers of thermal walls — no longer hardcoded to
//  two (hot bottom / cold top).

#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/interfaces/ISweep.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_bgk.hpp>
#include <OpenCAL/dynamics/force/boussinesq.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/assert_policy.hpp>

#include <random>

namespace opencal {

/// Post-collision sweep: apply per-zone wall temperatures using the
/// Material system.  Each wall node's temperature is read from its
/// assigned Material (via material_ids → material_table).
template <typename ThermalLattice>
class MaterialTemperatureWallSweep : public core::ISweep {
public:
    MaterialTemperatureWallSweep(
        domain::PdfView<ThermalLattice>& g_pdfs,
        std::span<const core::Index> wall_nodes,
        const std::vector<int16_t>& material_ids,
        const MaterialTable& material_table)
        : g_pdfs_(g_pdfs),
          wall_nodes_(wall_nodes.begin(), wall_nodes.end()),
          material_ids_(&material_ids),
          material_table_(&material_table)
    {}

    void execute(int current_parity, core::Index) override {
        int next_parity = 1 - current_parity;
        core::Vector<core::real_t, ThermalLattice::D> u_zero{};

        for (core::Index idx : wall_nodes_) {
            int16_t mid = (*material_ids_)[idx];
            if (mid < 0 || static_cast<size_t>(mid) >= material_table_->size())
                continue;

            const auto& mat = (*material_table_)[mid];
            if (!mat.temperature) continue;

            core::real_t T_wall = *mat.temperature;
            for (int q = 0; q < ThermalLattice::Q; ++q) {
                core::real_t geq = dynamics::thermal::compute_geq<ThermalLattice>(q, T_wall, u_zero);
                g_pdfs_.f(idx, q, next_parity) = geq;
            }
        }
    }

private:
    domain::PdfView<ThermalLattice>& g_pdfs_;
    std::vector<core::Index> wall_nodes_;
    const std::vector<int16_t>* material_ids_;
    const MaterialTable* material_table_;
};


template <typename FL, typename TL>
class BoussinesqThermalModel : public IPhysicsModel<FL> {
public:
    std::string_view name() const override { return "BoussinesqThermal"; }
    std::string_view description() const override { return "Boussinesq thermal convection with per-zone materials"; }
    std::vector<int> supported_dimensions() const override { return {2}; }

    void configure(cfg::View physics_view) override {
        Ra_ = core::get_val_or<double>(physics_view, "Ra", 0.0);
        Pr_ = core::get_val_or<double>(physics_view, "Pr", 0.71);

        ASSERT_ENSURE(Ra_ > 0, ConfigValidationFailed, "Physics.Ra",
            "BoussinesqThermal: Physics.Ra is required and must be > 0");

        thermal_dynamics_type_ = core::get_val_or<std::string>(physics_view, "ThermalDynamics", "ThermalBGK");

        OPENCAL_INFO("BoussinesqThermal: Ra=", Ra_, " Pr=", Pr_, " ThermalDynamics=", thermal_dynamics_type_);
    }

    PhysicsSpec derive_physics(const GridSpec& grid) const override {
        (void)grid;
        PhysicsSpec ps;
        double tau   = 0.55;
        double omega = 1.0 / tau;
        double tau_T = 0.5 + (tau - 0.5) / Pr_;

        ps.tau   = static_cast<core::real_t>(tau);
        ps.need_force_field = true;

        tau_T_  = tau_T;
        omega_T_ = 1.0 / tau_T;

        OPENCAL_INFO("tau=", tau, " tau_T=", tau_T);
        return ps;
    }

    void init_fields(
        SimulationAssembly<FL>& sim,
        const SimulationSpec<FL>& spec,
        const std::vector<preprocessing::ZoneDescriptor>& zones,
        const preprocessing::DistanceField* /*sdf*/) const override
    {
        const core::Index num_nodes = spec.grid.num_nodes();
        const core::Index Nx = spec.grid.Nx, Ny = spec.grid.Ny, Nz = spec.grid.Nz;

        // ── 0. Collect thermal walls from Materials ──────────────────────
        // Scan the material table for entries with temperature set.
        // Compute dT = max(T) - min(T) for the Boussinesq buoyancy strength.
        double T_hot = 0.0, T_cold = 0.0;
        bool has_twall = false;
        for (const auto& mat : sim.material_table) {
            if (!mat.temperature) continue;
            double t = static_cast<double>(*mat.temperature);
            if (!has_twall) { T_hot = t; T_cold = t; has_twall = true; }
            else { if (t > T_hot) T_hot = t; if (t < T_cold) T_cold = t; }
        }
        ASSERT_ENSURE(has_twall, ConfigValidationFailed, "Zones.temperature",
            "BoussinesqThermal: at least one zone with temperature > 0 required");

        double dT   = T_hot - T_cold;
        if (dT <= 0.0) dT = 1.0;  // single-temperature wall: use unit dT
        double T_ref = 0.5 * (T_hot + T_cold);
        double H_lb = static_cast<double>(std::max<core::Index>(1, Ny));
        double nu   = FL::cs_sq * (static_cast<double>(spec.physics.tau) - 0.5);
        double alpha = TL::cs_sq * (tau_T_ - 0.5);
        double g_beta = Ra_ * nu * alpha / (dT * H_lb * H_lb * H_lb);

        g_beta_ = g_beta;
        T_ref_  = T_ref;

        OPENCAL_INFO("BoussinesqThermal: T_hot=", T_hot, " T_cold=", T_cold,
                     " dT=", dT, " H_lb=", H_lb,
                     " g_beta=", g_beta, " nu=", nu, " alpha=", alpha);

        // ── 1. Initialize velocity PDF (distribution 0) ──────────────────
        auto& pdfs = sim.primary_pdf();
        core::Vector<core::real_t, FL::D> u_zero{};
        for (core::Index i = 0; i < num_nodes; ++i)
            for (int q = 0; q < FL::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<FL>(q, core::RHO_0, u_zero);

        // ── 2. Create typed views from pre-allocated storage ──────────────
        // Storage was allocated by compile() based on model declarations.
        ASSERT_ENSURE(!sim.additional_field_storage.empty(),
            ConfigValidationFailed, "additional_distributions",
            "BoussinesqThermal: additional distribution storage not pre-allocated by compile()");
        auto g_pdfs_ptr = std::make_shared<domain::PdfView<TL>>(
            *sim.additional_field_storage[0], Nx, Ny, Nz,
            spec.grid.per_x, spec.grid.per_y, spec.grid.per_z);
        sim.additional_pdf_holders.push_back(g_pdfs_ptr);
        domain::PdfView<TL>& g_pdfs = *g_pdfs_ptr;

        // Temperature scalar field was pre-allocated by compile()
        auto it_T = sim.additional_fields.find("temperature");
        ASSERT_ENSURE(it_T != sim.additional_fields.end(),
            ConfigValidationFailed, "additional_fields",
            "BoussinesqThermal: temperature field not pre-allocated by compile()");
        domain::ScalarView& T = it_T->second;

        // ── 3. Initialize thermal PDF from zone temperatures ─────────────
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> pert(-0.05, 0.05);

        for (core::Index i = 0; i < num_nodes; ++i) {
            double T_val = T_ref;  // default: reference temperature

            // Apply per-material temperature for wall nodes
            int16_t mid = sim.material_ids[i];
            if (mid >= 0 && static_cast<size_t>(mid) < sim.material_table.size()) {
                const auto& mat = sim.material_table[mid];
                if (mat.temperature)
                    T_val = static_cast<double>(*mat.temperature);
            }
            T_val += pert(rng);

            T(i) = static_cast<core::real_t>(T_val);
            for (int q = 0; q < TL::Q; ++q) {
                core::real_t geq = dynamics::thermal::compute_geq<TL>(
                    q, static_cast<core::real_t>(T_val), u_zero);
                g_pdfs.f(i, q, 0) = g_pdfs.f(i, q, 1) = geq;
            }
        }

    }

    /// Create typed components and register sweeps with the scheduler.
    /// Called by compile() after init_fields().
    void assemble(SimulationAssembly<FL>& sim,
                  const SimulationSpec<FL>& spec) const override
    {
        // Thermal PdfView holder is at additional_pdf_holders.back()
        ASSERT_ENSURE(!sim.additional_pdf_holders.empty(),
            ConfigValidationFailed, "additional_pdf_holders",
            "BoussinesqThermal: PdfView holder not found");
        auto g_pdfs_ptr = std::static_pointer_cast<domain::PdfView<TL>>(
            sim.additional_pdf_holders.back());
        domain::PdfView<TL>& g_pdfs = *g_pdfs_ptr;

        auto it_T = sim.additional_fields.find("temperature");
        ASSERT_ENSURE(it_T != sim.additional_fields.end(),
            ConfigValidationFailed, "additional_fields",
            "BoussinesqThermal: temperature field not found");
        domain::ScalarView& T = it_T->second;

        auto make_sweep = [&](auto& d, auto span) -> std::shared_ptr<core::ISweep> {
            if (spec.execution.backend == Backend::CpuOmp)
                return std::make_shared<pipeline::BackendDynamicsSweep<backend::CpuOmp>>(d, span);
            return std::make_shared<pipeline::BackendDynamicsSweep<backend::CpuSerial>>(d, span);
        };

        // ── Thermal dynamics (distribution 1) ────────────────────────
        [[maybe_unused]] auto& reg = dynamics::thermal::ThermalBgkDynamics<TL>::_registered;

        auto dyn_ptr = core::ComponentFactory<core::IDynamics,
            domain::PdfView<TL>&, domain::ScalarView&,
            const domain::MacroView&, core::real_t
        >::instance().create(thermal_dynamics_type_, g_pdfs, T, sim.macro, static_cast<core::real_t>(omega_T_));

        ASSERT_ENSURE(dyn_ptr != nullptr, InvalidArgument, "ThermalDynamics",
                      "BoussinesqThermal: unknown thermal dynamics type '" + thermal_dynamics_type_ + "'");
        auto therm_dyn = std::shared_ptr<core::IDynamics>(std::move(dyn_ptr));

        sim.additional_dynamics.push_back(therm_dyn);
        auto fluid = sim.index_lists->fluid();
        if (!fluid.empty())
            sim.scheduler->add_inner_collision(make_sweep(*therm_dyn, fluid));

        // ── Boussinesq buoyancy force (Phase A) ─────────────────────────
        auto bf = std::make_shared<dynamics::force::BoussinesqForce>(
            T, sim.force_field.value(),
            std::span<const core::Index>(fluid.data(), fluid.size()),
            static_cast<core::real_t>(g_beta_),
            static_cast<core::real_t>(T_ref_),
            1);
        sim.scheduler->add_pre_collision_sweep(std::move(bf));

        // ── Thermal wall BC (Phase C) ───────────────────────────────────
        std::vector<core::Index> wall_nodes;
        for (auto flag : {core::NodeFlag::SOLID_BOUNCE_BACK, core::NodeFlag::SOLID_CURVED}) {
            auto indices = sim.index_lists->get_nodes(flag);
            wall_nodes.insert(wall_nodes.end(), indices.begin(), indices.end());
        }
        if (!wall_nodes.empty()) {
            auto tw_sweep = std::make_shared<MaterialTemperatureWallSweep<TL>>(
                g_pdfs, std::span<const core::Index>(wall_nodes),
                sim.material_ids, sim.material_table);
            sim.scheduler->add_post_collision_sweep(std::move(tw_sweep));
        }
    }

    // ── N-distribution overrides ─────────────────────────────────────

    int num_distributions() const override { return 2; }

    std::vector<std::string> additional_scalar_fields() const override {
        return {"temperature"};
    }

    core::real_t relaxation_frequency(int i, const PhysicsSpec& ps) const override {
        if (i == 0) return ps.omega();
        return static_cast<core::real_t>(omega_T_);
    }

    bool has_interaction_force() const override { return true; }

    bool needs_thermal_boundary() const override { return true; }

    std::optional<BoussinesqForceParams> boussinesq_force_params() const override {
        return BoussinesqForceParams{
            static_cast<core::real_t>(g_beta_),
            static_cast<core::real_t>(T_ref_),
            1  // gravity_dir = y
        };
    }

    LatticeTag distribution_tag(int i) const override {
        ASSERT_INDEX_IN(static_cast<std::size_t>(i), 2);
        if (i == 0) return lattice_tag_of<FL>;
        return lattice_tag_of<TL>;
    }

    std::string collision_type(int i) const override {
        ASSERT_INDEX_IN(static_cast<std::size_t>(i), 2);
        if (i == 0) return "BGK";
        return thermal_dynamics_type_;
    }

    double tau_T()   const { return tau_T_; }
    double omega_T() const { return omega_T_; }
    double g_beta()  const { return g_beta_; }
    double T_ref()   const { return T_ref_; }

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
    std::string thermal_dynamics_type_ = "ThermalBGK";
    mutable double tau_T_ = 0.55, omega_T_ = 1.0 / 0.55;
    mutable double g_beta_ = 0, T_ref_ = 0.5;
};

} // namespace opencal
