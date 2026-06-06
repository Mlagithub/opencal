#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/config.hpp>
#include <OpenCAL/io/cli_args.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/dynamics/relaxation/bgk.hpp>
#include <OpenCAL/boundaries/wall/bounce_back.hpp>
#include <OpenCAL/boundaries/wall/moving_wall.hpp>
#include <OpenCAL/pipeline/simulation_builder.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/point_probe.hpp>
#include <OpenCAL/observers/kinetic_energy.hpp>
#include <string>
#include <memory>
#include <filesystem>

int main(int argc, char* argv[]) {
    using namespace opencal;

    // 0. Parse CLI
    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    std::string log_path = args.output_dir() + "/cavity_2d.log";
    io::init_lbm_logger(log_path);
    kp::io::message("Starting LBM 2D Cavity Solver...");
    kp::io::message("Config: " + args.config_path());
    kp::io::message("Output: " + args.output_dir());

    try {
        // 1. Load configuration
        io::LBMConfig cfg;
        cfg.load(args.config_path());
        std::filesystem::create_directories(args.output_dir());

        float dx_val = cfg.get_or<paramweave::DomainDxKey>(1.0f);
        core::Index Nx, Ny, Nz;
        core::Vector<float, 3> domain_min;
        cfg.compute_grid(dx_val, Nx, Ny, Nz, domain_min);

        double u_lbm = cfg.get_or<paramweave::PhysicsLatticevelocityKey>(0.05);
        double Re   = cfg.get<paramweave::PhysicsReKey>();
        double tau  = 3.0 * (u_lbm * Ny / Re) + 0.5;
        double omega = 1.0 / tau;

        kp::io::message("Grid: " + std::to_string(Nx) + "x" + std::to_string(Ny) +
                        ", Re=" + std::to_string(Re) + ", tau=" + std::to_string(tau));

        // 2. Preprocessing pipeline
        core::Vector<float, 3> vol_dx{dx_val, dx_val, dx_val};
        preprocessing::PreprocessingPipeline pp;
        pp.set_domain(Nx, Ny, Nz, domain_min, vol_dx);

        for (const auto& z : cfg.zones()) {
            pp.add_zone(z.name(), z.create_indicator(),
                        z.node_flag(), z.boundary_kind(), z.velocity());
        }

        auto prep = pp.execute();
        core::Index num_nodes = Nx * Ny * Nz;
        kp::io::message("Nodes: fluid=" + std::to_string(prep.index_lists.fluid().size()) +
                        " solid=" + std::to_string(prep.index_lists.solid_bounce_back().size()) +
                        " moving=" + std::to_string(prep.index_lists.get_nodes(core::NodeFlag::MOVING_WALL).size()));

        // 3. Fields and dynamics
        pipeline::SimulationBuilder<core::lattice::D2Q9> builder(num_nodes);
        auto pdfs = builder.pdfs();
        auto macro = builder.macro();

        auto bgk = std::make_shared<dynamics::relaxation::BgkDynamics<core::lattice::D2Q9>>(
            pdfs, macro, omega, Nx, Ny);

        // 4. SimulationBuilder
        
        builder.with_omega(omega).with_grid(Nx, Ny)
               .with_index_lists(std::make_shared<domain::IndexLists>(prep.index_lists))
               .with_dynamics(bgk);

        for (const auto& zd : prep.zones) {
            auto indices = prep.index_lists.get_nodes(zd.flag_type);
            if (indices.empty()) continue;

            if (zd.boundary_kind == "BounceBack") {
                builder.with_boundary_processor(
                    std::make_shared<boundaries::wall::BounceBack<core::lattice::D2Q9>>(
                        pdfs, prep.flag_field, indices, Nx, Ny));
            } else if (zd.boundary_kind == "MovingWall") {
                core::Vector<core::real_t, 2> wu{
                    static_cast<core::real_t>(zd.velocity[0]),
                    static_cast<core::real_t>(zd.velocity[1])};
                builder.with_boundary_processor(
                    std::make_shared<boundaries::wall::MovingWall<core::lattice::D2Q9>>(
                        pdfs, macro, prep.flag_field, indices, wu, Nx, Ny));
            }
        }

        // 5. Observers
        core::Index center_idx = (Ny/2) * Nx + (Nx/2);
        builder.with_periodic_observer(
            std::make_shared<observers::PointProbe>(
                macro, center_idx, 10,
                args.output_dir() + "/center_probe.csv"), 10);
        builder.with_periodic_observer(
            std::make_shared<observers::KineticEnergy>(
                macro, 100,
                args.output_dir() + "/kinetic_energy.csv"), 100);
        builder.with_convergence_from_config(cfg);

        auto sim = builder.build();

        // 6. Initialize PDFs
        for (core::Index i = 0; i < num_nodes; ++i)
            for (int q = 0; q < core::lattice::D2Q9::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<core::lattice::D2Q9>(
                        q, 1.0, core::Vector<core::real_t, 2>{0,0});

        // 7. Main loop — unified output via ObserverOutput
        observers::ObserverOutput obs_out(args.output_dir());
        obs_out.register_vti("field");
        auto max_steps = cfg.get_or<paramweave::ExecutionMaxstepsKey>(5000);
        auto log_interval = cfg.get_or<paramweave::ExecutionLogintervalKey>(100);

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
                obs_out.write_vti_snapshot("field", macro, step, Nx, Ny, Nz,
                                           dx_val, dx_val, dx_val);
                kp::io::message("Step " + std::to_string(step) +
                                " residual: " + std::to_string(sim.residual()));
            }
        }
        obs_out.write_vti_snapshot("field", macro, max_steps, Nx, Ny, Nz,
                                   dx_val, dx_val, dx_val);
        obs_out.write_manifest(Nx, Ny, Nz, Re, tau);
        kp::io::message("Done.");

    } catch (const std::exception& e) {
        kp::io::error(e.what());
        return 1;
    }
    return 0;
}
