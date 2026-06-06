#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/config.hpp>
#include <OpenCAL/io/cli_args.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/dynamics/relaxation/bgk.hpp>
#include <OpenCAL/boundaries/wall/bounce_back.hpp>
#include <OpenCAL/boundaries/wall/interpolated_bb.hpp>
#include <OpenCAL/boundaries/inlet_outlet/velocity_inlet/nee.hpp>
#include <OpenCAL/boundaries/inlet_outlet/outflow/convective_outflow.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/preprocessing/link_detector.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/force_coefficients.hpp>
#include <OpenCAL/pipeline/simulation_builder.hpp>
#include <memory>
#include <string>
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
        io::init_lbm_logger(args.output_dir() + "/cylinder_2d_ibb.log");
        kp::io::message("Starting 2D Cylinder Flow with Interpolated BB...");

        // 1. Domain sizing
        float dx_val = cfg.get_or<paramweave::DomainDxKey>(1.0f);
        core::Index Nx, Ny, Nz;
        core::Vector<float, 3> domain_min;
        cfg.compute_grid(dx_val, Nx, Ny, Nz, domain_min);
        core::Index num_nodes = Nx * Ny * Nz;
        core::Vector<float, 3> vol_dx{dx_val, dx_val, dx_val};

        kp::io::message("Grid: " + std::to_string(Nx) + "x" + std::to_string(Ny));

        // 2. Preprocessing — classify nodes
        preprocessing::PreprocessingPipeline pp;
        pp.set_domain(Nx, Ny, Nz, domain_min, vol_dx);
        for (const auto& z : cfg.zones())
            pp.add_zone(z.name(), z.create_indicator(),
                        z.node_flag(), z.boundary_kind(), z.velocity());
        auto prep = pp.execute();

        kp::io::message("Fluid: " + std::to_string(prep.index_lists.fluid().size()) +
                        " solid: " + std::to_string(prep.index_lists.solid_bounce_back().size()) +
                        " curved: " + std::to_string(prep.index_lists.get_nodes(core::NodeFlag::SOLID_CURVED).size()));

        // 3. Link detection for curved wall
        //    Find the CylinderIndicator from the config zones
        std::shared_ptr<preprocessing::IGeometryIndicator> cylinder_ind;
        for (const auto& z : cfg.zones())
            if (z.boundary_kind() == "CurvedWall")
                cylinder_ind = z.create_indicator();

        preprocessing::LinkDetector<core::lattice::D2Q9> detector(
            prep.flag_field, *cylinder_ind, Nx, Ny, Nz, domain_min, vol_dx);
        auto cut_links = detector.detect();
        auto links_by_wall = preprocessing::LinkDetector<core::lattice::D2Q9>::by_wall(cut_links);
        kp::io::message("Cut-links detected: " + std::to_string(cut_links.size()));

        // 4. LBM parameters
        double u_lbm = cfg.get_or<paramweave::PhysicsLatticevelocityKey>(0.05);
        double Re    = cfg.get<paramweave::PhysicsReKey>();
        double D     = 40.0;  // cylinder diameter in lattice units
        double nu    = u_lbm * D / Re;
        double tau   = 3.0 * nu + 0.5;
        double omega = 1.0 / tau;
        kp::io::message("Re=" + std::to_string(Re) + " D=" + std::to_string(D) +
                        " tau=" + std::to_string(tau));

        // 5. SimulationBuilder
        

        // 6. Fields & dynamics
        pipeline::SimulationBuilder<core::lattice::D2Q9> builder(num_nodes);
        auto pdfs = builder.pdfs();
        auto macro = builder.macro();

        auto bgk = std::make_shared<dynamics::relaxation::BgkDynamics<core::lattice::D2Q9>>(
            pdfs, macro, omega, Nx, Ny);

        builder.with_omega(omega).with_grid(Nx, Ny)
               .with_index_lists(std::make_shared<domain::IndexLists>(prep.index_lists))
               .with_dynamics(bgk);

        // BounceBack for domain walls
        auto bounce_indices = prep.index_lists.solid_bounce_back();
        if (!bounce_indices.empty())
            builder.with_boundary_processor(
                std::make_shared<boundaries::wall::BounceBack<core::lattice::D2Q9>>(
                    pdfs, prep.flag_field, bounce_indices, Nx, Ny));

        // InterpolatedBB for curved cylinder
        if (!links_by_wall.empty())
            builder.with_boundary_processor(
                std::make_shared<boundaries::wall::InterpolatedBB<core::lattice::D2Q9>>(
                    pdfs, Nx, Ny, Nz, links_by_wall));

        // NEE inlet
        auto inlet_indices = prep.index_lists.inlet_velocity();
        if (!inlet_indices.empty()) {
            core::Vector<core::real_t, 2> ut{static_cast<core::real_t>(u_lbm), 0};
            builder.with_boundary_processor(
                std::make_shared<boundaries::inlet_outlet::velocity_inlet::NeeVelocityInlet<core::lattice::D2Q9>>(
                    pdfs, macro, prep.flag_field, inlet_indices,
                    ut, Nx, Ny, Nz, 1, 0));
        }

        // Convective outlet
        auto outlet_indices = prep.index_lists.outlet();
        if (!outlet_indices.empty())
            builder.with_boundary_processor(
                std::make_shared<boundaries::inlet_outlet::outflow::ConvectiveOutflow<core::lattice::D2Q9>>(
                    pdfs, macro, prep.flag_field, outlet_indices,
                    Nx, Ny, Nz, -1, 0));

        // 7. Force coefficients on cylinder
        auto cyl_indices = std::vector<core::Index>(
            prep.index_lists.get_nodes(core::NodeFlag::SOLID_CURVED).begin(),
            prep.index_lists.get_nodes(core::NodeFlag::SOLID_CURVED).end());
        if (!cyl_indices.empty()) {
            core::Vector<core::real_t, 2> flow_dir{1, 0};
            core::real_t A = static_cast<core::real_t>(D);  // frontal area = diameter
            builder.with_periodic_observer(
                std::make_shared<observers::ForceCoefficients<core::lattice::D2Q9>>(
                    pdfs, cyl_indices, 50,
                    args.output_dir() + "/force_coeffs_ibb.csv",
                    flow_dir, A, static_cast<core::real_t>(u_lbm)), 50);
        }

        builder.with_convergence_from_config(cfg);
        auto sim = builder.build();

        // 8. Initialize PDFs
        for (core::Index i = 0; i < num_nodes; ++i)
            for (int q = 0; q < core::lattice::D2Q9::Q; ++q)
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<core::lattice::D2Q9>(
                        q, 1.0, core::Vector<core::real_t, 2>{0,0});

        // 9. Main loop — unified output
        observers::ObserverOutput obs_out(args.output_dir());
        obs_out.register_vti("field");
        auto max_steps   = cfg.get_or<paramweave::ExecutionMaxstepsKey>(50000);
        auto log_interval = cfg.get_or<paramweave::ExecutionLogintervalKey>(5000);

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
                kp::io::message("Step " + std::to_string(step));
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
