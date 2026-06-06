#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/config.hpp>
#include <OpenCAL/io/cli_args.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/dynamics/relaxation/bgk.hpp>
#include <OpenCAL/boundaries/wall/bounce_back.hpp>
#include <OpenCAL/pipeline/simulation_builder.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/line_probe.hpp>
#include <OpenCAL/observers/mass_flow_rate.hpp>
#include <string>
#include <memory>
#include <vector>
#include <filesystem>
#include <cmath>

int main(int argc, char* argv[]) {
    using namespace opencal;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        // 1. Load config
        io::LBMConfig cfg;
        cfg.load(args.config_path());
        std::filesystem::create_directories(args.output_dir());

        io::init_lbm_logger(args.output_dir() + "/poiseuille_2d.log");
        kp::io::message("Starting 2D Poiseuille Flow Solver...");

        float dx_val = cfg.get_or<paramweave::DomainDxKey>(1.0f);
        core::Index Nx, Ny, Nz;
        core::Vector<float, 3> domain_min;
        cfg.compute_grid(dx_val, Nx, Ny, Nz, domain_min);
        core::Index num_nodes = Nx * Ny * Nz;

        double u_lbm = cfg.get_or<paramweave::PhysicsLatticevelocityKey>(0.01);
        double Re    = cfg.get<paramweave::PhysicsReKey>();
        double H     = static_cast<double>(Ny - 2);  // channel height (excl. walls)
        double nu    = u_lbm * H / Re;
        double tau   = 3.0 * nu + 0.5;
        double omega = 1.0 / tau;

        kp::io::message("Grid: " + std::to_string(Nx) + "x" + std::to_string(Ny) +
                        ", H=" + std::to_string(H) + ", Re=" + std::to_string(Re) +
                        ", tau=" + std::to_string(tau));

        // 2. Preprocessing
        core::Vector<float, 3> vol_dx{dx_val, dx_val, dx_val};
        preprocessing::PreprocessingPipeline pp;
        pp.set_domain(Nx, Ny, Nz, domain_min, vol_dx);
        for (const auto& z : cfg.zones())
            pp.add_zone(z.name(), z.create_indicator(),
                        z.node_flag(), z.boundary_kind(), z.velocity());

        auto prep = pp.execute();
        kp::io::message("Fluid: " + std::to_string(prep.index_lists.fluid().size()) +
                        " solid: " + std::to_string(prep.index_lists.solid_bounce_back().size()));

        // 3. Fields and dynamics — periodic in x, body force driven
        core::Vector<core::real_t, 2> body_force{1.0e-6, 0.0};
        pipeline::SimulationBuilder<core::lattice::D2Q9> builder(num_nodes);
        auto pdfs = builder.pdfs();
        auto macro = builder.macro();

        auto bgk = std::make_shared<dynamics::relaxation::BgkDynamics<core::lattice::D2Q9>>(
            pdfs, macro, omega, Nx, Ny, Nz, true, false, false, body_force);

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
            }
        }

        // 5. Observers
        // Vertical line probe at x = Nx/2
        std::vector<core::Index> center_line;
        for (core::Index y = 1; y < Ny - 1; ++y)
            center_line.push_back(y * Nx + Nx / 2);

        builder.with_periodic_observer(
            std::make_shared<observers::LineProbe>(
                macro, center_line, 2000,
                args.output_dir() + "/centerline_profile.csv"), 2000);

        // Mass flow rate at mid-plane
        std::vector<core::Index> mid_plane;
        for (core::Index y = 1; y < Ny - 1; ++y)
            mid_plane.push_back(y * Nx + Nx / 2);
        builder.with_periodic_observer(
            std::make_shared<observers::MassFlowRate>(
                macro, prep.flag_field, mid_plane, 0, 500,
                args.output_dir() + "/mass_flow_rate.csv"), 500);

        builder.with_convergence_from_config(cfg);

        auto sim = builder.build();

        // 6. Initialize PDFs
        for (core::Index i = 0; i < num_nodes; ++i)
            for (int q = 0; q < core::lattice::D2Q9::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<core::lattice::D2Q9>(
                        q, 1.0, core::Vector<core::real_t, 2>{0,0});

        // 7. Main loop — unified output
        observers::ObserverOutput obs_out(args.output_dir());
        obs_out.register_vti("field");
        auto max_steps   = cfg.get_or<paramweave::ExecutionMaxstepsKey>(20000);
        auto log_interval = cfg.get_or<paramweave::ExecutionLogintervalKey>(2000);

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
        obs_out.write_manifest(Nx, Ny, Nz, 0, 0);
        kp::io::message("Done.");

    } catch (const std::exception& e) {
        kp::io::error(e.what());
        return 1;
    }
    return 0;
}
