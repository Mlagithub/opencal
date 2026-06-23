#pragma once
// ============================================================================
//  thermal_convection.hpp — ThermalConvectionModel
// ============================================================================
//
//  Registered as "ThermalConvection" in ModelRegistry.

#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_bgk.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/assert_policy.hpp>

#include <random>

namespace opencal
{

    template <typename FL, typename TL>
    class ThermalConvectionModel : public IPhysicsModel
    {
    public:
        std::string_view name() const override { return "ThermalConvection"; }
        std::string_view description() const override { return "Boussinesq thermal convection with per-zone materials"; }
        std::vector<int> supported_dimensions() const override { return {2}; }

        void configure(cfg::View full_config) override
        {
            auto phys = full_config.subobj("Physics");
            cfg::View pv = phys ? *phys : full_config;

            Ra_ = core::get_val_or<double>(pv, "Ra", 0.0);
            Pr_ = core::get_val_or<double>(pv, "Pr", 0.71);
            thermal_dynamics_type_ = core::get_val_or<std::string>(pv, "ThermalDynamics", "ThermalBGK");

            ASSERT_ENSURE(Ra_ > 0, ConfigValidationFailed, "Physics.Ra",
                          "ThermalConvection: Physics.Ra is required and must be > 0");

            OPENCAL_INFO("ThermalConvection: Ra=", Ra_, " Pr=", Pr_, " ThermalDynamics=", thermal_dynamics_type_);
        }

        PhysicsSpec derive_physics(const GridSpec &grid) const override
        {
            (void)grid;
            PhysicsSpec ps;
            double tau = 0.55;
            double tau_T = 0.5 + (tau - 0.5) / Pr_;
            ps.tau = static_cast<core::real_t>(tau);
            ps.need_force_field = true;
            tau_T_ = tau_T;
            omega_T_ = 1.0 / tau_T;
            OPENCAL_INFO("tau=", tau, " tau_T=", tau_T);
            return ps;
        }

        std::vector<DistributionSpec> distribution_specs() const override
        {
            return {
                {"fluid", lattice_tag_of<FL>, true, true, {}, "BGK", 0.55, 1.0, {}},
                {"temperature", lattice_tag_of<TL>, false, false, {"temperature"}, thermal_dynamics_type_, tau_T_, 0.0, {}},
            };
        }

        std::vector<CouplingSpec> coupling_specs() const override
        {
            return {{"Boussinesq", {1}, {0}, {{"g_beta", g_beta_}, {"T_ref", T_ref_}, {"gravity_dir", int64_t(1)}}}};
        }

        void init_fields(
            SimulationAssembly &sim,
            const SimulationSpec &spec,
            const std::vector<preprocessing::ZoneDescriptor> & /*zones*/,
            const preprocessing::DistanceField * /*sdf*/) const override
        {
            // Use PdfView dimensions (local grid, includes halo) — spec.grid
            // is now the immutable global domain, not the per-rank local grid.
            const auto& pdfs0 = sim.distributions[0].pdf_view<FL>();
            const core::Index num_nodes = static_cast<core::Index>(pdfs0.nx())
                                        * pdfs0.ny() * pdfs0.nz();
            const core::Index Ny = spec.grid.Ny;

            // ── Detect temperature walls from materials ──
            double T_hot = 0.0, T_cold = 0.0;
            bool has_twall = false;
            for (const auto &mat : sim.material_table)
            {
                if (!mat.temperature)
                    continue;
                double t = static_cast<double>(*mat.temperature);
                if (!has_twall)
                {
                    T_hot = t;
                    T_cold = t;
                    has_twall = true;
                }
                else
                {
                    if (t > T_hot)
                        T_hot = t;
                    if (t < T_cold)
                        T_cold = t;
                }
            }
            ASSERT_ENSURE(has_twall, ConfigValidationFailed, "Zones.temperature",
                          "ThermalConvection: at least one zone with temperature > 0 required");

            double dT = T_hot - T_cold;
            if (dT <= 0.0)
                dT = 1.0;
            double T_ref = 0.5 * (T_hot + T_cold);
            double H_lb = static_cast<double>(std::max<core::Index>(1, Ny));
            double nu = FL::cs_sq * (0.55 - 0.5); // tau = 0.55
            double alpha = TL::cs_sq * (tau_T_ - 0.5);
            double g_beta = Ra_ * nu * alpha / (dT * H_lb * H_lb * H_lb);

            g_beta_ = g_beta;
            T_ref_ = T_ref;

            OPENCAL_INFO("ThermalConvection: T_hot=", T_hot, " T_cold=", T_cold,
                         " dT=", dT, " H_lb=", H_lb,
                         " g_beta=", g_beta, " nu=", nu, " alpha=", alpha);

            // ── Fluid PDF ──
            {
                ASSERT_ENSURE(sim.distributions.size() >= 2, InvalidArgument, "distributions",
                              "ThermalConvection: expected >= 2 distributions");
                auto &fd = sim.distributions[0];
                auto &pdfs = fd.pdf_view<FL>();
                core::Vector<core::real_t, FL::D> u_zero{};
                for (core::Index i = 0; i < num_nodes; ++i)
                    for (int q = 0; q < FL::Q; ++q)
                        pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                            dynamics::compute_feq<FL>(q, core::RHO_0, u_zero);
            }

            // ── Thermal PDF + temperature ──
            {
                auto &td = sim.distributions[1];
                auto &pdfs_t = td.pdf_view<TL>();
                auto &T = td.scalar_views.at("temperature");

                std::mt19937 rng(42);
                std::uniform_real_distribution<double> pert(-0.05, 0.05);

                for (core::Index i = 0; i < num_nodes; ++i)
                {
                    double T_val = T_ref;
                    int16_t mid = sim.material_ids[i];
                    if (mid >= 0 && static_cast<size_t>(mid) < sim.material_table.size())
                    {
                        const auto &mat = sim.material_table[mid];
                        if (mat.temperature)
                            T_val = static_cast<double>(*mat.temperature);
                    }
                    T_val += pert(rng);
                    T(i) = static_cast<core::real_t>(T_val);
                    core::Vector<core::real_t, TL::D> u_zero{};
                    for (int q = 0; q < TL::Q; ++q)
                    {
                        core::real_t geq = dynamics::thermal::compute_geq<TL>(
                            q, static_cast<core::real_t>(T_val), u_zero);
                        pdfs_t.f(i, q, 0) = pdfs_t.f(i, q, 1) = geq;
                    }
                }
            }
        }

        void assemble(SimulationAssembly &sim,
                      const SimulationSpec & /*spec*/) const override
        {
            // Register temperature wall BC sweep (Phase C) via escape hatch
            if (sim.distributions.size() < 2)
                return;
            auto &td = sim.distributions[1];

            std::vector<core::Index> wall_nodes;
            for (auto flag : {core::NodeFlag::SOLID_BOUNCE_BACK, core::NodeFlag::SOLID_CURVED})
            {
                auto indices = sim.index_lists->get_nodes(flag);
                wall_nodes.insert(wall_nodes.end(), indices.begin(), indices.end());
            }
            if (!wall_nodes.empty())
            {
                auto &pdfs_t = td.pdf_view<TL>();
                // Create wall sweep directly
                auto tw_sweep = std::make_shared<MaterialTemperatureWallSweep<TL>>(
                    pdfs_t, core::span<const core::Index>(wall_nodes.data(), wall_nodes.size()),
                    sim.material_ids, sim.material_table, *sim.flag_field);
                sim.scheduler->add_post_collision_sweep(std::move(tw_sweep));
            }
        }

        // ── MaterialTemperatureWallSweep (embedded) ───────────────────────
        template <typename ThermalLattice>
        class MaterialTemperatureWallSweep : public core::ISweep
        {
        public:
            MaterialTemperatureWallSweep(
                domain::PdfView<ThermalLattice> &g_pdfs,
                core::span<const core::Index> wall_nodes,
                const std::vector<int16_t> &material_ids,
                const MaterialTable &material_table,
                const domain::FlagField &flag_field)
                : g_pdfs_(g_pdfs),
                  wall_nodes_(wall_nodes.begin(), wall_nodes.end()),
                  material_ids_(&material_ids),
                  material_table_(&material_table),
                  flag_field_(&flag_field) {}

            void execute(int current_parity, core::Index) override
            {
                int next_parity = 1 - current_parity;
                core::Vector<core::real_t, ThermalLattice::D> u_zero{};
                for (core::Index idx : wall_nodes_)
                {
                    int16_t mid = (*material_ids_)[idx];
                    bool has_t = false;
                    core::real_t T_wall = 0;
                    if (mid >= 0 && static_cast<size_t>(mid) < material_table_->size()) {
                        const auto &mat = (*material_table_)[mid];
                        if (mat.temperature) {
                            has_t = true;
                            T_wall = static_cast<core::real_t>(*mat.temperature);
                        }
                    }

                    if (has_t) {
                        for (int q = 0; q < ThermalLattice::Q; ++q)
                        {
                            core::real_t geq = dynamics::thermal::compute_geq<ThermalLattice>(q, T_wall, u_zero);
                            g_pdfs_.f(idx, q, next_parity) = geq;
                        }
                    } else {
                        for (int q = 0; q < ThermalLattice::Q; ++q) {
                            auto opt_neighbor = domain::BlockDomain::neighbor_static<ThermalLattice>(
                                idx, q, g_pdfs_.nx(), g_pdfs_.ny(), g_pdfs_.nz(),
                                g_pdfs_.per_x(), g_pdfs_.per_y(), g_pdfs_.per_z());
                            if (opt_neighbor && flag_field_->get_flag(*opt_neighbor) == core::NodeFlag::FLUID) {
                                g_pdfs_.f(idx, q, next_parity) = g_pdfs_.f(*opt_neighbor, ThermalLattice::opp[q], next_parity);
                            }
                        }
                    }
                }
            }

        private:
            domain::PdfView<ThermalLattice> &g_pdfs_;
            std::vector<core::Index> wall_nodes_;
            const std::vector<int16_t> *material_ids_;
            const MaterialTable *material_table_;
            const domain::FlagField *flag_field_;
        };

    private:
        double Ra_ = 0, Pr_ = 0.71;
        std::string thermal_dynamics_type_ = "ThermalBGK";
        mutable double tau_T_ = 0.55, omega_T_ = 1.0 / 0.55;
        mutable double g_beta_ = 0, T_ref_ = 0.5;
    };

    // ── Self-registration ────────────────────────────────────────────────
    static const ModelRegistrar<ThermalConvectionModel<core::lattice::D2Q9, core::lattice::D2Q5>>
        _reg_tc_d2q9_d2q5{"ThermalConvection", LatticeTag::D2Q9};

} // namespace opencal
