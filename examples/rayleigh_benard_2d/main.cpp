#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/config.hpp>
#include <OpenCAL/io/cli_args.hpp>

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D2Q5.hpp>

#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/scalar_field.hpp>

#include <OpenCAL/dynamics/relaxation/bgk.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_bgk.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_boundary.hpp>
#include <OpenCAL/dynamics/force/boussinesq.hpp>

#include <OpenCAL/boundaries/wall/bounce_back.hpp>

#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/point_probe.hpp>

#include <OpenCAL/pipeline/simulation_builder.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <memory>
#include <string>
#include <cmath>
#include <filesystem>
#include <random>
#include <fstream>

int main(int argc, char* argv[]) {
    using namespace opencal;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        // =====================================================================
        // 1. Configuration
        // =====================================================================
        io::LBMConfig cfg;
        cfg.load(args.config_path());
        std::filesystem::create_directories(args.output_dir());
        io::init_lbm_logger(args.output_dir() + "/rayleigh_benard.log");
        kp::io::message("=== Phase 7: 2D Rayleigh-Benard Convection ===");

        // =====================================================================
        // 2. Grid
        // =====================================================================
        float dx_val = static_cast<float>(cfg.get_or<paramweave::DomainDxKey>(1.0f));
        core::Index Nx, Ny, Nz;
        core::Vector<float, 3> domain_min;
        cfg.compute_grid(dx_val, Nx, Ny, Nz, domain_min);
        core::Vector<float, 3> dx{dx_val, dx_val, dx_val};
        core::Index num_nodes = Nx * Ny * Nz;
        kp::io::message("Grid: " + std::to_string(Nx) + "x" + std::to_string(Ny) + "x" + std::to_string(Nz));

        // =====================================================================
        // 3. Physics
        // =====================================================================
        double Ra     = cfg.get<paramweave::PhysicsRaKey>();
        double Pr     = cfg.get<paramweave::PhysicsPrKey>();
        double T_hot  = cfg.get_or<paramweave::PhysicsTHotKey>(1.0);
        double T_cold = cfg.get_or<paramweave::PhysicsTColdKey>(0.0);
        double delta_T = T_hot - T_cold;
        double H_lb = static_cast<double>(Ny);  // lattice height

        double tau    = 0.8;
        double nu     = core::lattice::D2Q9::cs_sq * (tau - 0.5);
        double tau_T  = 0.5 + (tau - 0.5) / Pr;
        double alpha  = core::lattice::D2Q5::cs_sq * (tau_T - 0.5);
        double g_beta = Ra * nu * alpha / (delta_T * H_lb * H_lb * H_lb);
        double omega  = 1.0 / tau;
        double omega_T = 1.0 / tau_T;
        double T_ref  = 0.5 * (T_hot + T_cold);

        kp::io::message("Ra=" + std::to_string(Ra) + " Pr=" + std::to_string(Pr));
        kp::io::message("tau=" + std::to_string(tau) + " tau_T=" + std::to_string(tau_T));
        kp::io::message("nu=" + std::to_string(nu) + " alpha=" + std::to_string(alpha));

        // =====================================================================
        // 4. Preprocessing
        // =====================================================================
        preprocessing::PreprocessingPipeline pp;
        pp.set_domain(Nx, Ny, Nz, domain_min, dx);
        for (const auto& z : cfg.zones())
            pp.add_zone(z.name(), z.create_indicator(),
                        z.node_flag(), z.boundary_kind(), z.velocity());
        auto prep = pp.execute();
        kp::io::message("Fluid: " + std::to_string(prep.index_lists.fluid().size())
                        + " solid: " + std::to_string(prep.index_lists.solid_bounce_back().size()));

        // =====================================================================
        // 5. Fields
        // =====================================================================
        using FluidLattice    = core::lattice::D2Q9;
        using ThermalLattice  = core::lattice::D2Q5;

        auto g_storage = std::make_shared<domain::FieldStorage>(num_nodes, 2 * ThermalLattice::Q);
        auto g_pdfs = domain::PdfView<ThermalLattice>(*g_storage);
        
        auto t_storage = std::make_shared<domain::FieldStorage>(num_nodes, 1, T_ref);
        auto temperature = domain::ScalarView(*t_storage);

        // =====================================================================
        // 6. Dynamics
        // =====================================================================
        pipeline::SimulationBuilder<FluidLattice> builder(num_nodes);
        auto pdfs = builder.pdfs();
        auto macro = builder.macro();

        auto fluid_dyn = std::make_shared<dynamics::relaxation::BgkDynamics<FluidLattice>>(
            pdfs, macro, omega, Nx, Ny, Nz, true, false, false);

        auto thermal_dyn = std::make_shared<dynamics::thermal::ThermalBgkDynamics<
            ThermalLattice, FluidLattice>>(
            g_pdfs, temperature, macro, omega_T, Nx, Ny, Nz,
            true, false, false);

        // =====================================================================
        // 7. SimulationBuilder
        // =====================================================================
        
        builder.with_omega(omega)
               .with_grid(Nx, Ny, Nz)
               .with_index_lists(std::make_shared<domain::IndexLists>(prep.index_lists))
               .with_force_field(true)
               .with_dynamics(fluid_dyn);

        // Fluid boundaries from zone descriptors
        for (const auto& zd : prep.zones) {
            auto indices = prep.index_lists.get_nodes(zd.flag_type);
            if (indices.empty()) continue;
            if (zd.boundary_kind == "BounceBack") {
                builder.with_boundary_processor(
                    std::make_shared<boundaries::wall::BounceBack<FluidLattice>>(
                        pdfs, prep.flag_field, indices, Nx, Ny, Nz));
            }
        }

        // Observer
        core::Index center_idx = (Ny / 2) * Nx + (Nx / 2);
        builder.with_periodic_observer(
            std::make_shared<observers::PointProbe>(
                macro, center_idx, 100, args.output_dir() + "/center_probe.csv"), 100);

        builder.with_convergence_from_config(cfg);
        auto sim = builder.build();

        // Connect ForceView to fluid dynamics (so BGK reads buoyancy)
        fluid_dyn->set_force_field(sim.force_field ? &sim.force_field.value() : nullptr);

        // =====================================================================
        // 8. Thermal boundaries (identify by y-coordinate)
        // =====================================================================
        std::vector<core::Index> bottom_nodes, top_nodes;
        auto solid_indices = prep.index_lists.solid_bounce_back();
        for (core::Index idx : solid_indices) {
            core::Index x, y;
            domain::index_to_coord(idx, Nx, x, y);
            if (y == 0) {
                bottom_nodes.push_back(idx);
            } else {
                top_nodes.push_back(idx);
            }
        }

        auto thermal_bottom = std::make_shared<dynamics::thermal::ThermalDirichletBC<ThermalLattice>>(
            g_pdfs, temperature, prep.flag_field,
            std::span<const core::Index>(bottom_nodes), Nx, Ny, Nz, T_hot);
        auto thermal_top = std::make_shared<dynamics::thermal::ThermalDirichletBC<ThermalLattice>>(
            g_pdfs, temperature, prep.flag_field,
            std::span<const core::Index>(top_nodes), Nx, Ny, Nz, T_cold);

        sim.scheduler->add_boundary_sweep(
            std::make_shared<pipeline::BoundarySweep>(thermal_bottom));
        sim.scheduler->add_boundary_sweep(
            std::make_shared<pipeline::BoundarySweep>(thermal_top));

        kp::io::message("Thermal walls: bottom=" + std::to_string(bottom_nodes.size())
                        + " top=" + std::to_string(top_nodes.size()));

        // =====================================================================
        // 9. Thermal collision (FLUID nodes only to preserve wall BCs)
        // =====================================================================
        auto fluid_nodes = std::vector<core::Index>(
            prep.index_lists.fluid().begin(), prep.index_lists.fluid().end());

        auto thermal_sweep = std::make_shared<pipeline::DynamicsSweep>(
            *thermal_dyn, std::span<const core::Index>(fluid_nodes));
        sim.scheduler->add_inner_collision(thermal_sweep);

        // =====================================================================
        // 10. Boussinesq force
        // =====================================================================
        auto buoyancy = std::make_shared<dynamics::force::BoussinesqForce>(
            temperature, *sim.force_field,
            std::span<const core::Index>(fluid_nodes),
            static_cast<core::real_t>(g_beta),
            static_cast<core::real_t>(T_ref), 1);

        sim.scheduler->add_pre_collision_sweep(buoyancy);

        // =====================================================================
        // 11. Initialize
        // =====================================================================
        for (core::Index i = 0; i < num_nodes; ++i)
            for (int q = 0; q < FluidLattice::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<FluidLattice>(q, 1.0,
                        core::Vector<core::real_t, 2>{0, 0});

        std::mt19937 rng(42);
        std::uniform_real_distribution<double> dist(-0.001, 0.001);

        for (core::Index iy = 0; iy < Ny; ++iy) {
            double y_frac = static_cast<double>(iy) / static_cast<double>(Ny - 1);
            double T_init = T_cold + delta_T * (1.0 - y_frac);
            for (core::Index ix = 0; ix < Nx; ++ix) {
                core::Index idx = iy * Nx + ix;
                double T_val = T_init + dist(rng);
                temperature.value(idx) = static_cast<core::real_t>(T_val);
                core::Vector<core::real_t, 2> u0{0, 0};
                for (int q = 0; q < ThermalLattice::Q; ++q)
                    g_pdfs.f(idx, q, 0) = g_pdfs.f(idx, q, 1) =
                        dynamics::thermal::compute_geq<ThermalLattice>(
                            q, static_cast<core::real_t>(T_val), u0);
            }
        }

        // =====================================================================
        // 12. Main loop
        // =====================================================================
        observers::ObserverOutput obs_out(args.output_dir());
        obs_out.register_vti("field");
        auto max_steps    = cfg.get_or<paramweave::ExecutionMaxstepsKey>(50000);
        auto log_interval = cfg.get_or<paramweave::ExecutionLogintervalKey>(2000);

        auto compute_nu = [&]() -> double {
            double conv_flux = 0.0, n = 0;
            for (core::Index iy = 1; iy < Ny - 1; ++iy) {
                for (core::Index ix = 0; ix < Nx; ++ix) {
                    core::Index idx = iy * Nx + ix;
                    if (prep.flag_field.get_flag(idx) != core::NodeFlag::FLUID) continue;
                    double y_frac = static_cast<double>(iy) / (Ny - 1.0);
                    double T_mean = T_cold + delta_T * (1.0 - y_frac);
                    conv_flux += macro.uy(idx) * (temperature.value(idx) - T_mean);
                    n += 1.0;
                }
            }
            conv_flux /= std::max(n, 1.0);
            return 1.0 + (H_lb / (alpha * delta_T)) * conv_flux;
        };

        kp::io::message("Starting main loop: " + std::to_string(max_steps) + " steps...");

        for (core::Index step = 0; step < core::Index(max_steps); ++step) {
            sim.scheduler->execute_step();
            if (sim.has_diverged()) {
                kp::io::error("DIVERGED at step " + std::to_string(step) +
                              " — numerical blowup detected");
                return 1;
            }
            if (sim.has_converged()) {
                kp::io::message("Converged at step " + std::to_string(step) +
                                ", residual: " + std::to_string(sim.residual()));
                break;
            }

            if (step % log_interval == 0) {
                double ek = 0.0, max_u2 = 0.0;
                for (core::Index i = 0; i < num_nodes; ++i) {
                    double u2 = macro.ux(i)*macro.ux(i) + macro.uy(i)*macro.uy(i);
                    ek += 0.5 * macro.rho(i) * u2;
                    if (u2 > max_u2) max_u2 = u2;
                }
                double Nu = compute_nu();
                kp::io::message("Step " + std::to_string(step)
                                + " KE=" + std::to_string(ek)
                                + " |u|max=" + std::to_string(std::sqrt(max_u2))
                                + " Nu=" + std::to_string(Nu));
                obs_out.write_vti_snapshot("field", macro, step, Nx, Ny, Nz,
                                           dx_val, dx_val, dx_val);
            }
        }

        kp::io::message("Done.");
    } catch (const std::exception& e) {
        kp::io::error(e.what());
        return 1;
    }
    return 0;
}
