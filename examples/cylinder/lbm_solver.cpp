#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/config.hpp>
#include <OpenCAL/io/cli_args.hpp>
#include <OpenCAL/io/exporter.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/dynamics/relaxation/bgk.hpp>
#include <OpenCAL/boundaries/wall/bounce_back.hpp>
#include <OpenCAL/boundaries/equilibrium_bc.hpp>
#include <OpenCAL/pipeline/simulation_builder.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <memory>
#include <string>
#include <cmath>
#include <filesystem>

int main(int argc, char* argv[]) {
    using namespace opencal::lbm;

    // 0. Parse CLI
    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        // 1. Load configuration
        io::LBMConfig cfg;
        cfg.load(args.config_path());
        std::filesystem::create_directories(args.output_dir());

        std::string log_path = args.output_dir() + "/cylinder.log";
        io::init_lbm_logger(log_path);
        kp::io::message("Starting 3D Cylinder Flow Solver...");
        kp::io::message("Config: " + args.config_path());
        kp::io::message("Output: " + args.output_dir());

        float dx_val = static_cast<float>(cfg.get_or<paramweave::DomainDxKey>(0.005));

        // 2. Determine domain size from the first Box zone
        core::Index Nx=0, Ny=0, Nz=0;
        core::Vector<float, 3> domain_min{0,0,0};

        for (const auto& z : cfg.zones()) {
            if (z.geometry_type() == "Box") {
                domain_min = z.box_min();
                auto dmax = z.box_max();
                Nx = std::max<core::Index>(1, std::ceil((dmax[0]-domain_min[0])/dx_val));
                Ny = std::max<core::Index>(1, std::ceil((dmax[1]-domain_min[1])/dx_val));
                Nz = std::max<core::Index>(1, std::ceil((dmax[2]-domain_min[2])/dx_val));
                break;
            }
        }
        if (Nx == 0) throw std::runtime_error("Need a Box zone for domain sizing.");

        core::Vector<float, 3> dx{dx_val, dx_val, dx_val};
        kp::io::message("Grid: " + std::to_string(Nx) + "x" + std::to_string(Ny) + "x" + std::to_string(Nz));

        // 3. Preprocessing pipeline
        preprocessing::PreprocessingPipeline pp;
        pp.set_domain(Nx, Ny, Nz, domain_min, dx);

        for (const auto& z : cfg.zones()) {
            pp.add_zone(z.name(), z.create_indicator(),
                        z.node_flag(), z.boundary_kind(), z.velocity());
        }

        auto prep = pp.execute();
        core::Index num_nodes = Nx * Ny * Nz;
        kp::io::message("Fluid: " + std::to_string(prep.index_lists.fluid().size()) +
                        " solid: " + std::to_string(prep.index_lists.solid_bounce_back().size()));

        // 4. LBM parameters
        double u_lbm = cfg.get_or<paramweave::PhysicsLatticevelocityKey>(0.05);
        double Re = cfg.get<paramweave::PhysicsReKey>();
        double tau = 3.0 * (u_lbm * 0.1 / dx_val / Re) + 0.5;
        double omega = 1.0 / tau;
        kp::io::message("tau=" + std::to_string(tau));

        // 5. Fields and dynamics
        auto pdfs = std::make_shared<domain::PdfField<core::lattice::D3Q19>>(num_nodes);
        auto macro = std::make_shared<domain::MacroField>(num_nodes);
        auto bgk = std::make_shared<dynamics::relaxation::BgkDynamics<core::lattice::D3Q19>>(
            *pdfs, *macro, omega, Nx, Ny, Nz);

        // 6. SimulationBuilder
        pipeline::SimulationBuilder<core::lattice::D3Q19> builder(num_nodes);
        builder.with_omega(omega).with_grid(Nx, Ny, Nz)
               .with_index_lists(std::make_shared<domain::IndexLists>(prep.index_lists))
               .with_dynamics(bgk);

        for (const auto& zd : prep.zones) {
            auto indices = prep.index_lists.get_nodes(zd.flag_type);
            if (zd.boundary_kind == "BounceBack") {
                builder.with_boundary_processor(
                    std::make_shared<boundaries::wall::BounceBack<core::lattice::D3Q19>>(
                        *pdfs, prep.flag_field, indices, Nx, Ny, Nz));
            } else if (zd.boundary_kind == "VelocityInlet") {
                core::Vector<core::real_t, 3> ut{
                    static_cast<core::real_t>(zd.velocity[0]),
                    static_cast<core::real_t>(zd.velocity[1]),
                    static_cast<core::real_t>(zd.velocity[2])};
                builder.with_boundary_processor(
                    std::make_shared<boundaries::EquilibriumVelocity<core::lattice::D3Q19>>(
                        *pdfs, *macro, indices, 1.0, ut));
            } else if (zd.boundary_kind == "ZeroGradientOutlet") {
                builder.with_boundary_processor(
                    std::make_shared<boundaries::ZeroGradientOutlet<core::lattice::D3Q19>>(
                        *pdfs, indices, 1, 0, 0, Nx, Ny, Nz));
            }
        }

        auto sim = builder.build();

        // 7. Initialize PDFs
        for (core::Index i = 0; i < num_nodes; ++i)
            for (int q = 0; q < core::lattice::D3Q19::Q; ++q)
                pdfs->f(i, q, 0) = pdfs->f(i, q, 1) =
                    dynamics::compute_feq<core::lattice::D3Q19>(
                        q, 1.0, core::Vector<core::real_t, 3>{0,0,0});

        // 8. Main loop
        io::Exporter vtk(*macro, Nx, Ny, Nz, dx[0], dx[1], dx[2]);
        auto max_steps = cfg.get_or<paramweave::ExecutionMaxstepsKey>(200);
        auto log_interval = cfg.get_or<paramweave::ExecutionLogintervalKey>(20);

        for (core::Index step = 0; step <= max_steps; ++step) {
            if (step > 0) sim.scheduler->execute_step();
            if (step % log_interval == 0) {
                vtk.write_vtk(args.output_dir() + "/cylinder_3d_step_" +
                              std::to_string(step) + ".vtk", true);
                kp::io::message("Step " + std::to_string(step));
            }
        }
        kp::io::message("Done.");

    } catch (const std::exception& e) {
        kp::io::error(e.what());
        return 1;
    }
    return 0;
}
