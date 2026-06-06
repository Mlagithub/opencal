#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/config.hpp>
#include <OpenCAL/io/cli_args.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/relaxation/bgk.hpp>
#include <OpenCAL/dynamics/relaxation/trt.hpp>
#include <OpenCAL/dynamics/relaxation/mrt.hpp>
#include <OpenCAL/pipeline/simulation_builder.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/kinetic_energy.hpp>
#include <OpenCAL/observers/enstrophy.hpp>
#include <string>
#include <memory>
#include <filesystem>
#include <cmath>

int main(int argc, char* argv[]) {
    using namespace opencal;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        io::LBMConfig cfg;
        cfg.load(args.config_path());
        std::filesystem::create_directories(args.output_dir());
        io::init_lbm_logger(args.output_dir() + "/taylor_green.log");
        kp::io::message("Starting 2D Taylor-Green Vortex Decay...");

        // 1. Domain: fixed 128x128 for Taylor-Green benchmark
        core::Index Nx = 128, Ny = 128, Nz = 1;
        core::Index num_nodes = Nx * Ny * Nz;
        kp::io::message("Grid: " + std::to_string(Nx) + "x" + std::to_string(Ny));

        // 2. LBM parameters
        double u0   = 0.05;  // initial max velocity
        double Re   = cfg.get_or<paramweave::PhysicsReKey>(100.0);
        double k    = 2.0 * 3.141592653589793 / static_cast<double>(Nx);
        double nu   = u0 / (Re * k);  // approximate
        double tau  = 3.0 * nu + 0.5;
        double omega = 1.0 / tau;
        kp::io::message("Re=" + std::to_string(Re) + " tau=" + std::to_string(tau) +
                        " nu=" + std::to_string(nu));

        // 3. Fields
        // 4. Choose collision model: 0=BGK, 1=TRT, 2=MRT
        int model = 0;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--trt") model = 1;
            if (a == "--mrt") model = 2;
        }

        pipeline::SimulationBuilder<core::lattice::D2Q9> builder(num_nodes);
        auto pdfs = builder.pdfs();
        auto macro = builder.macro();

        std::shared_ptr<core::IDynamics> dyn;
        if (model == 2) {
            dyn = std::make_shared<dynamics::relaxation::MrtDynamics<core::lattice::D2Q9>>(
                pdfs, macro, tau, Nx, Ny, Nz);
            kp::io::message("Collision: MRT");
        } else if (model == 1) {
            dyn = std::make_shared<dynamics::relaxation::TrtDynamics<core::lattice::D2Q9>>(
                pdfs, macro, tau, Nx, Ny, Nz);
            kp::io::message("Collision: TRT");
        } else {
            dyn = std::make_shared<dynamics::relaxation::BgkDynamics<core::lattice::D2Q9>>(
                pdfs, macro, omega, Nx, Ny, Nz, true, true);
            kp::io::message("Collision: BGK");
        }

        // 5. IndexLists — all nodes are FLUID (periodic domain)
        auto ils = std::make_shared<domain::IndexLists>();
        for (core::Index i = 0; i < num_nodes; ++i)
            ils->add_node(i, core::NodeFlag::FLUID);

        // 6. SimulationBuilder (no boundaries — all periodic)
        
        builder.with_omega(omega).with_grid(Nx, Ny)
               .with_index_lists(ils).with_dynamics(dyn);

        // Observers
        builder.with_periodic_observer(
            std::make_shared<observers::KineticEnergy>(macro, 50,
                args.output_dir() + "/kinetic_energy.csv"), 50);
        builder.with_periodic_observer(
            std::make_shared<observers::Enstrophy>(macro, Nx, Ny, 50,
                args.output_dir() + "/enstrophy.csv"), 50);

        builder.with_convergence_from_config(cfg);
        auto sim = builder.build();

        // 7. Initialize Taylor-Green vortex
        for (core::Index y = 0; y < Ny; ++y) {
            for (core::Index x = 0; x < Nx; ++x) {
                core::Index idx = y * Nx + x;
                core::real_t rx = 2.0 * 3.141592653589793 * static_cast<core::real_t>(x) / Nx;
                core::real_t ry = 2.0 * 3.141592653589793 * static_cast<core::real_t>(y) / Ny;
                core::real_t ux =  u0 * std::sin(rx) * std::cos(ry);
                core::real_t uy = -u0 * std::cos(rx) * std::sin(ry);

                core::Vector<core::real_t, 2> u{ux, uy};
                for (int q = 0; q < core::lattice::D2Q9::Q; ++q) {
                    core::real_t feq = dynamics::compute_feq<core::lattice::D2Q9>(q, 1.0, u);
                    pdfs.f(idx, q, 0) = feq;
                    pdfs.f(idx, q, 1) = feq;
                }
            }
        }
        kp::io::message("Initialized Taylor-Green vortex (u0=" + std::to_string(u0) + ")");

        // 8. Main loop — unified output
        observers::ObserverOutput obs_out(args.output_dir());
        obs_out.register_vti("field");
        auto max_steps = cfg.get_or<paramweave::ExecutionMaxstepsKey>(2000);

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
            if (step % 200 == 0) {
                obs_out.write_vti_snapshot("field", macro, step, Nx, Ny, Nz,
                                           1.0, 1.0, 1.0);
                kp::io::message("Step " + std::to_string(step));
            }
        }
        obs_out.write_vti_snapshot("field", macro, max_steps, Nx, Ny, Nz,
                                   1.0, 1.0, 1.0);
        obs_out.write_manifest(Nx, Ny, Nz, 0, 0);
        kp::io::message("Done.");

    } catch (const std::exception& e) {
        kp::io::error(e.what());
        return 1;
    }
    return 0;
}
