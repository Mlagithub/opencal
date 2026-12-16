#pragma once
// ============================================================================
//  thermal_convection.hpp — ThermalConvectionModel
// ============================================================================
//
//  Registered as "ThermalConvection" in ModelRegistry.

#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/core/constants.hpp>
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
            coupling_g_beta_ = core::get_val_or<double>(pv, "g_beta", 0.0);
            coupling_T_ref_ = core::get_val_or<double>(pv, "T_ref", 0.5);
            coupling_gravity_dir_ = static_cast<int>(
                core::get_val_or<int64_t>(pv, "gravity_dir", int64_t(1)));
        }

        LatticeTag primary_lattice() const override { return lattice_tag_of<FL>; }

        ModelDefinition definition() const override
        {
            return {"ThermalConvection",
                    {{"fluid", BlockKind::Fluid, lattice_tag_of<FL>, {}, true, true, "BGK"},
                     {"temperature", BlockKind::Scalar, lattice_tag_of<TL>,
                      {"temperature"}, false, false, thermal_dynamics_type_}}};
        }

        std::vector<CouplingSpec> coupling_specs() const override
        {
            return {BoussinesqCoupling{1, 0, coupling_g_beta_,
                                       coupling_T_ref_,
                                       coupling_gravity_dir_}};
        }

        std::vector<ScalarBoundarySpec> scalar_boundaries() const override
        {
            return {MaterialTemperatureWallSpec{"temperature"}};
        }

        void initialize_fields(
            SimulationAssembly &sim,
            const pipeline::BlockMap &blocks,
            const Config &spec,
            const std::vector<preprocessing::ZoneDescriptor> & /*zones*/,
            const preprocessing::DistanceField * /*sdf*/) const override
        {
            double tau_f = 0.55;
            double tau_T = 0.5 + (tau_f - 0.5) / Pr_;
            tau_T_ = tau_T;

            auto& fd = *blocks.at("fluid");
            auto& td = *blocks.at("temperature");

            fd.tau = static_cast<core::real_t>(tau_f);
            td.tau = static_cast<core::real_t>(tau_T);

            auto& pdfs0 = fd.pdf_view<FL>();
            core::Index num_nodes = spec.grid.num_nodes();
            core::Index Ny = spec.grid.Ny;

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
                auto &blk = sim.block();
                ASSERT_ENSURE(blk.distributions.size() >= 2, InvalidArgument, "distributions",
                              "ThermalConvection: expected >= 2 distributions");
                auto &fd = blk.distributions[0];
                auto &pdfs = fd.pdf_view<FL>();
                core::Vector<core::real_t, FL::D> u_zero{};
                for (core::Index i = 0; i < num_nodes; ++i)
                    for (int q = 0; q < FL::Q; ++q)
                        pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                            dynamics::compute_feq<FL>(q, core::RHO_0, u_zero);
            }

            // ── Thermal PDF + temperature ──
            {
                auto &td = sim.block().distributions[1];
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

        // ── MaterialTemperatureWallSweep is built by the sweep registry ───────

    private:
        double Ra_ = 0, Pr_ = 0.71;
        std::string thermal_dynamics_type_ = "ThermalBGK";
        mutable double tau_T_ = 0.55, omega_T_ = 1.0 / 0.55;
        mutable double g_beta_ = 0, T_ref_ = 0.5;
        // Coupling inputs are parsed once at the model boundary.
        double coupling_g_beta_ = 0.0;
        double coupling_T_ref_ = 0.5;
        int coupling_gravity_dir_ = 1;
    };

    // ── Self-registration ────────────────────────────────────────────────
    OPENCAL_REGISTER_BUILDER(
        ModelRegistry::instance(),
        (ModelKey{"ThermalConvection", LatticeTag::D2Q9}),
        (make_model<
            ThermalConvectionModel<core::lattice::D2Q9, core::lattice::D2Q5>>),
        tc_d2q9_d2q5);

} // namespace opencal
