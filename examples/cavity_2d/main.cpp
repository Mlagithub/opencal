#include <OpenCAL/OpenCAL.hpp>
#include <string>
#include <memory>
#include <filesystem>

int main(int argc, char* argv[]) {
    using namespace opencal;

    // 0. Parse CLI
    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    std::string log_path = args.output_dir() + "/cavity_2d.log";
    init_lbm_logger(log_path);
    OPENCAL_INFO("Starting LBM 2D Cavity Solver...");
    OPENCAL_INFO("Config: " + args.config_path());
    OPENCAL_INFO("Output: " + args.output_dir());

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

        OPENCAL_INFO("Grid: " + std::to_string(Nx) + "x" + std::to_string(Ny) +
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
        OPENCAL_INFO("Nodes: fluid=" + std::to_string(prep.index_lists.fluid().size()) +
                        " solid=" + std::to_string(prep.index_lists.solid_bounce_back().size()) +
                        " moving=" + std::to_string(prep.index_lists.get_nodes(core::NodeFlag::MOVING_WALL).size()));

        // 3. Fields and dynamics
        pipeline::SimulationBuilder<core::lattice::D2Q9> builder(num_nodes);
        builder.with_backend(cfg.backend())
               .with_grid(Nx, Ny);
        auto pdfs = builder.pdfs();
        auto macro = builder.macro();

        auto bgk = std::make_shared<dynamics::relaxation::BgkDynamics<core::lattice::D2Q9>>(
            pdfs, macro, omega);

        // 4. SimulationBuilder

        builder.with_omega(omega)
               .with_index_lists(std::make_shared<domain::IndexLists>(prep.index_lists))
               .with_dynamics(bgk);

        for (const auto& zd : prep.zones) {
            auto indices = prep.index_lists.get_nodes(zd.flag_type);
            if (indices.empty()) continue;

            if (zd.boundary_kind == "BounceBack") {
                builder.with_boundary_processor(
                    std::make_shared<boundaries::wall::BounceBack<core::lattice::D2Q9>>(
                        pdfs, prep.flag_field, indices));
            } else if (zd.boundary_kind == "MovingWall") {
                core::Vector<core::real_t, 2> wu{
                    static_cast<core::real_t>(zd.velocity[0]),
                    static_cast<core::real_t>(zd.velocity[1])};
                builder.with_boundary_processor(
                    std::make_shared<boundaries::wall::MovingWall<core::lattice::D2Q9>>(
                        pdfs, macro, prep.flag_field, indices, wu));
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
        builder.with_performance_from_config(cfg);

        auto sim = builder.build();

        // 6. Initialize PDFs
        for (core::Index i = 0; i < num_nodes; ++i)
            for (int q = 0; q < core::lattice::D2Q9::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<core::lattice::D2Q9>(
                        q, 1.0, core::Vector<core::real_t, 2>{0,0});

        // 7. Main loop �?unified output via ObserverOutput
        observers::ObserverOutput obs_out(args.output_dir());
        obs_out.register_vti("field");
        auto max_steps = cfg.get_or<paramweave::ExecutionMaxstepsKey>(5000);
        auto log_interval = cfg.get_or<paramweave::ExecutionLogintervalKey>(100);

        core::Index step = 0;
        for (; step < core::Index(max_steps); ++step) {
            sim.scheduler->execute_step();
            if (sim.has_diverged()) {
                OPENCAL_ERROR("DIVERGED at step " + std::to_string(step) +
                              " �?numerical blowup detected");
                return 1;
            }
            if (sim.has_converged()) {
                OPENCAL_INFO("Converged at step " + std::to_string(step) +
                                ", residual: " + std::to_string(sim.residual()));
                break;
            }
            if (step % log_interval == 0) {
                obs_out.write_vti_snapshot("field", macro, step);
                OPENCAL_INFO("Step " + std::to_string(step) +
                                " residual: " + std::to_string(sim.residual()));
            }
        }
        obs_out.write_vti_snapshot("field", macro, max_steps);
        obs_out.write_manifest(Nx, Ny, Nz, Re, tau);
        sim.timer.report(num_nodes, step);
        OPENCAL_INFO("Done.");

    } catch (const std::exception& e) {
        OPENCAL_ERROR(e.what());
        return 1;
    }
    return 0;
}
