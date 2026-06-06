#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/config.hpp>
#include <OpenCAL/io/cli_args.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/dynamics/relaxation/bgk.hpp>
#include <OpenCAL/boundaries/wall/bounce_back.hpp>
#include <OpenCAL/boundaries/inlet_outlet/velocity_inlet/nee.hpp>
#include <OpenCAL/boundaries/inlet_outlet/outflow/convective_outflow.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/force_coefficients.hpp>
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
        // 1. Load configuration
        io::LBMConfig cfg;
        cfg.load(args.config_path());
        std::filesystem::create_directories(args.output_dir());

        io::init_lbm_logger(args.output_dir() + "/cylinder.log");
        kp::io::message("Starting 3D Cylinder Flow (NEE + ConvectiveOutlet)...");

        float dx_val = static_cast<float>(cfg.get_or<paramweave::DomainDxKey>(0.005));

        // 2. Domain size computed from zone geometry + Dx
        core::Index Nx, Ny, Nz;
        core::Vector<float, 3> domain_min;
        cfg.compute_grid(dx_val, Nx, Ny, Nz, domain_min);

        core::Vector<float, 3> dx{dx_val, dx_val, dx_val};
        kp::io::message("Grid: " + std::to_string(Nx) + "x" + std::to_string(Ny) + "x" + std::to_string(Nz));

        // 3. Preprocessing
        preprocessing::PreprocessingPipeline pp;
        pp.set_domain(Nx, Ny, Nz, domain_min, dx);
        for (const auto& z : cfg.zones())
            pp.add_zone(z.name(), z.create_indicator(),
                        z.node_flag(), z.boundary_kind(), z.velocity());
        auto prep = pp.execute();
        core::Index num_nodes = Nx * Ny * Nz;
        kp::io::message("Fluid: " + std::to_string(prep.index_lists.fluid().size()) +
                        " solid: " + std::to_string(prep.index_lists.solid_bounce_back().size()));

        // 4. LBM parameters
        double u_lbm = cfg.get_or<paramweave::PhysicsLatticevelocityKey>(0.05);
        double Re = cfg.get<paramweave::PhysicsReKey>();
        double tau = 3.0 * (u_lbm * 0.1 / dx_val / Re) + 0.5;
        double omega = 1.0 / tau;
        kp::io::message("Re=" + std::to_string(Re) + " tau=" + std::to_string(tau));

        // 5. Fields & dynamics
        pipeline::SimulationBuilder<core::lattice::D3Q19> builder(num_nodes);
        auto pdfs = builder.pdfs();
        auto macro = builder.macro();

        auto bgk = std::make_shared<dynamics::relaxation::BgkDynamics<core::lattice::D3Q19>>(
            pdfs, macro, omega, Nx, Ny, Nz,
            false, false, true);  // per_z=true: periodic in z (infinite cylinder)

        // 6. SimulationBuilder
        
        builder.with_omega(omega).with_grid(Nx, Ny, Nz)
               .with_index_lists(std::make_shared<domain::IndexLists>(prep.index_lists))
               .with_dynamics(bgk);

        for (const auto& zd : prep.zones) {
            auto indices = prep.index_lists.get_nodes(zd.flag_type);
            if (indices.empty()) continue;

            if (zd.boundary_kind == "BounceBack") {
                builder.with_boundary_processor(
                    std::make_shared<boundaries::wall::BounceBack<core::lattice::D3Q19>>(
                        pdfs, prep.flag_field, indices, Nx, Ny, Nz));
            } else if (zd.boundary_kind == "VelocityInlet") {
                core::Vector<core::real_t, 3> ut{
                    static_cast<core::real_t>(zd.velocity[0]),
                    static_cast<core::real_t>(zd.velocity[1]),
                    static_cast<core::real_t>(zd.velocity[2])};
                builder.with_boundary_processor(
                    std::make_shared<boundaries::inlet_outlet::velocity_inlet::NeeVelocityInlet<core::lattice::D3Q19>>(
                        pdfs, macro, prep.flag_field, indices,
                        ut, Nx, Ny, Nz, 1, 0));   // wall_dir=+1 (east), axis=x
            } else if (zd.boundary_kind == "ZeroGradientOutlet" || zd.boundary_kind == "ConvectiveOutlet") {
                builder.with_boundary_processor(
                    std::make_shared<boundaries::inlet_outlet::outflow::ConvectiveOutflow<core::lattice::D3Q19>>(
                        pdfs, macro, prep.flag_field, indices,
                        Nx, Ny, Nz, -1, 0));      // wall_dir=-1 (west into domain), axis=x
            }
        }

        // 7. Observers
        // Force coefficients on the cylinder surface
        auto cyl_indices = std::vector<core::Index>(
            prep.index_lists.solid_bounce_back().begin(),
            prep.index_lists.solid_bounce_back().end());
        if (!cyl_indices.empty()) {
            core::Vector<core::real_t, 3> flow_dir{1, 0, 0};
            core::real_t D  = 0.1f;        // cylinder diameter
            core::real_t A  = D * 0.1f;    // frontal area (span × diameter)
            builder.with_periodic_observer(
                std::make_shared<observers::ForceCoefficients<core::lattice::D3Q19>>(
                    pdfs, cyl_indices, 10,
                    args.output_dir() + "/force_coeffs.csv",
                    flow_dir, A, static_cast<core::real_t>(u_lbm)), 10);
        }

        builder.with_convergence_from_config(cfg);
        auto sim = builder.build();

        // 8. Initialize PDFs
        for (core::Index i = 0; i < num_nodes; ++i)
            for (int q = 0; q < core::lattice::D3Q19::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<core::lattice::D3Q19>(
                        q, 1.0, core::Vector<core::real_t, 3>{0,0,0});

        // 9. Main loop — unified output
        observers::ObserverOutput obs_out(args.output_dir());
        obs_out.register_vti("field");
        auto max_steps   = cfg.get_or<paramweave::ExecutionMaxstepsKey>(200);
        auto log_interval = cfg.get_or<paramweave::ExecutionLogintervalKey>(20);

        for (core::Index step = 0; step <= max_steps; ++step) {
            if (step > 0) {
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
            }
            if (step % log_interval == 0) {
                obs_out.write_vti_snapshot("field", macro, step, Nx, Ny, Nz,
                                           dx[0], dx[1], dx[2]);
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
