#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/config.hpp>
#include <OpenCAL/io/cli_args.hpp>

#include <OpenCAL/core/lattice/D2Q9.hpp>

#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/force_field.hpp>

#include <OpenCAL/dynamics/relaxation/bgk.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/pseudopotential.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/interaction_force.hpp>

#include <OpenCAL/boundaries/wall/bounce_back.hpp>

#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/point_probe.hpp>

#include <OpenCAL/pipeline/simulation_builder.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <memory>
#include <string>
#include <cmath>
#include <filesystem>

int main(int argc, char* argv[]) {
    using namespace opencal;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        // 1. Config
        io::LBMConfig cfg;
        cfg.load(args.config_path());
        std::filesystem::create_directories(args.output_dir());
        io::init_lbm_logger(args.output_dir() + "/bubble_rise.log");
        kp::io::message("=== Phase 8: 2D Bubble Rise (Shan-Chen Multiphase) ===");

        // 2. Grid
        float dx_val = static_cast<float>(cfg.get_or<paramweave::DomainDxKey>(1.0f));
        core::Index Nx, Ny, Nz;
        core::Vector<float, 3> domain_min;
        cfg.compute_grid(dx_val, Nx, Ny, Nz, domain_min);
        core::Vector<float, 3> dx{dx_val, dx_val, dx_val};
        core::Index num_nodes = Nx * Ny * Nz;
        kp::io::message("Grid: " + std::to_string(Nx) + "x" + std::to_string(Ny));

        // 3. Physics
        double tau     = 0.8;
        double omega   = 1.0 / tau;
        double G       = -5.0;   // stronger phase separation
        double gravity = -5e-6;  // negative = downward in y

        double rho_liquid = 1.8;
        double rho_vapor  = 0.2;
        double T_ref = 0.5 * (rho_liquid + rho_vapor);

        kp::io::message("tau=" + std::to_string(tau) + " G=" + std::to_string(G)
                        + " g=" + std::to_string(gravity));

        // 4. Preprocessing
        preprocessing::PreprocessingPipeline pp;
        pp.set_domain(Nx, Ny, Nz, domain_min, dx);
        for (const auto& z : cfg.zones())
            pp.add_zone(z.name(), z.create_indicator(),
                        z.node_flag(), z.boundary_kind(), z.velocity());
        auto prep = pp.execute();
        kp::io::message("Fluid: " + std::to_string(prep.index_lists.fluid().size())
                        + " solid: " + std::to_string(prep.index_lists.solid_bounce_back().size()));

        // 5. Fields
        using Lattice = core::lattice::D2Q9;
        // 6. Dynamics
        pipeline::SimulationBuilder<Lattice> builder(num_nodes);
        auto pdfs = builder.pdfs();
        auto macro = builder.macro();

        auto bgk = std::make_shared<dynamics::relaxation::BgkDynamics<Lattice>>(
            pdfs, macro, omega, Nx, Ny, Nz, false, false, false);

        dynamics::multiphase::ShanChenEOS sc_eos(1.0);

        auto sc_dyn = std::make_shared<dynamics::multiphase::ShanChenDynamics<
            Lattice, dynamics::multiphase::ShanChenEOS>>(
            pdfs, macro, prep.flag_field, Nx, Ny, Nz, *bgk, sc_eos, G);

        // Set gravity INSIDE pre_collision_hook (survives ForceView::clear)
        sc_dyn->set_gravity(static_cast<core::real_t>(gravity), 1);

        // Set wall wetting: neutral (midpoint of liquid/vapor ψ)
        core::real_t psi_l = sc_eos.psi(static_cast<core::real_t>(rho_liquid));
        core::real_t psi_v = sc_eos.psi(static_cast<core::real_t>(rho_vapor));
        core::real_t wall_psi = 0.5 * (psi_l + psi_v);
        sc_dyn->set_wall_psi(wall_psi);

        kp::io::message("Dynamics: Shan-Chen G=" + std::to_string(G)
                        + " wall_psi=" + std::to_string(wall_psi));

        // 7. SimulationBuilder
        
        builder.with_omega(omega)
               .with_grid(Nx, Ny, Nz)
               .with_index_lists(std::make_shared<domain::IndexLists>(prep.index_lists))
               .with_force_field(true)
               .with_dynamics(sc_dyn);

        for (const auto& zd : prep.zones) {
            auto indices = prep.index_lists.get_nodes(zd.flag_type);
            if (indices.empty()) continue;
            if (zd.boundary_kind == "BounceBack") {
                builder.with_boundary_processor(
                    std::make_shared<boundaries::wall::BounceBack<Lattice>>(
                        pdfs, prep.flag_field, indices, Nx, Ny, Nz));
            }
        }

        // Observer: probe at domain center
        core::Index center_idx = (Ny / 2) * Nx + (Nx / 2);
        builder.with_periodic_observer(
            std::make_shared<observers::PointProbe>(
                macro, center_idx, 100, args.output_dir() + "/bubble_probe.csv"), 100);

        builder.with_convergence_from_config(cfg);
        auto sim = builder.build();

        bgk->set_force_field(sim.force_field ? &sim.force_field.value() : nullptr);
        sc_dyn->set_force_field(sim.force_field ? &sim.force_field.value() : nullptr);

        // 8. Initialize: dense liquid everywhere, smooth circular bubble
        int bubble_cx = Nx / 2;
        int bubble_cy = Ny / 5;
        double bubble_r = Ny / 10.0;
        double W = 3.0;  // interface width (lattice nodes)

        for (core::Index iy = 0; iy < Ny; ++iy) {
            for (core::Index ix = 0; ix < Nx; ++ix) {
                core::Index idx = iy * Nx + ix;
                double dx_v = static_cast<double>(static_cast<int>(ix) - bubble_cx);
                double dy_v = static_cast<double>(static_cast<int>(iy) - bubble_cy);
                double dist = std::sqrt(dx_v*dx_v + dy_v*dy_v) - bubble_r;
                double smooth = 0.5 * (1.0 + std::tanh(dist / W));

                core::real_t rho_init = static_cast<core::real_t>(
                    rho_vapor + (rho_liquid - rho_vapor) * smooth);

                for (int q = 0; q < Lattice::Q; ++q) {
                    pdfs.f(idx, q, 0) = pdfs.f(idx, q, 1) =
                        dynamics::compute_feq<Lattice>(q, rho_init,
                            core::Vector<core::real_t, 2>{0, 0});
                }
                macro.rho(idx) = rho_init;
            }
        }

        // 9. Main loop — unified output
        observers::ObserverOutput obs_out(args.output_dir());
        obs_out.register_vti("field");
        auto max_steps    = cfg.get_or<paramweave::ExecutionMaxstepsKey>(10000);
        auto log_interval = cfg.get_or<paramweave::ExecutionLogintervalKey>(500);

        kp::io::message("Starting main loop: " + std::to_string(max_steps) + " steps...");

        for (core::Index step = 0; step < core::Index(max_steps); ++step) {
            // Gravity is applied INSIDE pre_collision_hook — no manual set needed!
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
                // Track bubble centroid (center of mass of light phase)
                double cy_sum = 0.0, mass_sum = 0.0;
                for (core::Index iy = 0; iy < Ny; ++iy) {
                    for (core::Index ix = 0; ix < Nx; ++ix) {
                        core::Index idx = iy * Nx + ix;
                        if (macro.rho(idx) < T_ref) {
                            double mass_defect = T_ref - macro.rho(idx);
                            cy_sum += static_cast<double>(iy) * mass_defect;
                            mass_sum += mass_defect;
                        }
                    }
                }
                double bubble_y = mass_sum > 0 ? cy_sum / mass_sum : 0.0;

                double ek = 0.0;
                for (core::Index i = 0; i < num_nodes; ++i) {
                    double u2 = macro.ux(i)*macro.ux(i) + macro.uy(i)*macro.uy(i);
                    ek += 0.5 * macro.rho(i) * u2;
                }

                kp::io::message("Step " + std::to_string(step)
                                + " KE=" + std::to_string(ek)
                                + " bubble_y=" + std::to_string(bubble_y));
                obs_out.write_vti_snapshot("field", macro, step, Nx, Ny, Nz,
                                           dx[0], dx[1], dx[2]);
            }
        }

        kp::io::message("Done.");
    } catch (const std::exception& e) {
        kp::io::error(e.what());
        return 1;
    }
    return 0;
}
