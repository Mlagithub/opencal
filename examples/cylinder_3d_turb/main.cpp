#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/config.hpp>
#include <OpenCAL/io/cli_args.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/backend/cpu_omp.hpp>

// Phase 6 collision models
#include <OpenCAL/dynamics/relaxation/regularized.hpp>
#include <OpenCAL/dynamics/relaxation/central_moment.hpp>
#include <OpenCAL/dynamics/relaxation/cumulant.hpp>

// Phase 6 SGS models
#include <OpenCAL/dynamics/sgs/smagorinsky.hpp>
#include <OpenCAL/dynamics/sgs/wale.hpp>
#include <OpenCAL/dynamics/sgs/sgs_decorator.hpp>

// Phase 6 boundary conditions
#include <OpenCAL/boundaries/wall/specular_reflection.hpp>
#include <OpenCAL/boundaries/wall/partial_bb.hpp>

// Existing boundary conditions
#include <OpenCAL/boundaries/wall/bounce_back.hpp>
#include <OpenCAL/boundaries/inlet_outlet/velocity_inlet/nee.hpp>
#include <OpenCAL/boundaries/inlet_outlet/outflow/convective_outflow.hpp>

// Phase 6 observers
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/time_averaged_field.hpp>
#include <OpenCAL/observers/force_coefficients.hpp>
#include <OpenCAL/observers/strouhal_number.hpp>

// Pipeline
#include <OpenCAL/pipeline/simulation_builder.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <memory>
#include <string>
#include <cmath>
#include <filesystem>
#include <iostream>

int main(int argc, char* argv[]) {
    using namespace opencal;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        // =========================================================================
        // 1. Configuration
        // =========================================================================
        io::LBMConfig cfg;
        cfg.load(args.config_path());
        std::filesystem::create_directories(args.output_dir());

        io::init_lbm_logger(args.output_dir() + "/cylinder_3d_turb.log");
        kp::io::message("=== Phase 6: 3D Turbulent Cylinder Flow (Re=3900) ===");

        float dx_val = static_cast<float>(cfg.get_or<paramweave::DomainDxKey>(0.02));

        // =========================================================================
        // 2. Grid from zone geometry
        // =========================================================================
        core::Index Nx, Ny, Nz;
        core::Vector<float, 3> domain_min;
        cfg.compute_grid(dx_val, Nx, Ny, Nz, domain_min);

        core::Vector<float, 3> dx{dx_val, dx_val, dx_val};
        kp::io::message("Grid: " + std::to_string(Nx) + "x" + std::to_string(Ny)
                        + "x" + std::to_string(Nz));

        // =========================================================================
        // 3. Preprocessing
        // =========================================================================
        preprocessing::PreprocessingPipeline pp;
        pp.set_domain(Nx, Ny, Nz, domain_min, dx);
        for (const auto& z : cfg.zones())
            pp.add_zone(z.name(), z.create_indicator(),
                        z.node_flag(), z.boundary_kind(), z.velocity());
        auto prep = pp.execute();
        core::Index num_nodes = Nx * Ny * Nz;
        kp::io::message("Fluid: " + std::to_string(prep.index_lists.fluid().size())
                        + " solid: " + std::to_string(prep.index_lists.solid_bounce_back().size()));

        // =========================================================================
        // 4. LBM parameters
        // =========================================================================
        double u_lbm = cfg.get_or<paramweave::PhysicsLatticevelocityKey>(0.05);
        double Re = cfg.get<paramweave::PhysicsReKey>();
        // τ = 3·ν_lb + 0.5, ν_lb = u_lbm·D_lb / Re
        // D_lb = cylinder diameter in lattice nodes = (D_phys / dx)
        double D_phys = cfg.get_or<paramweave::PhysicsL0Key>(0.1);
        double D_lb = D_phys / dx_val;
        double nu_lb = u_lbm * D_lb / Re;
        double tau = 3.0 * nu_lb + 0.5;
        double omega = 1.0 / tau;
        kp::io::message("Re=" + std::to_string(Re)
                        + " D_lb=" + std::to_string(D_lb)
                        + " nu_lb=" + std::to_string(nu_lb)
                        + " tau=" + std::to_string(tau)
                        + " omega=" + std::to_string(omega));

        // =========================================================================
        // 5. Fields
        // =========================================================================
        using Lattice = core::lattice::D3Q19;
        // =========================================================================
        // 6. Dynamics selection: choose collision model + optional SGS
        // =========================================================================
        // For Re=3900, use Smagorinsky SGS decorator around BGK base.
        // The SGS model provides eddy viscosity; BGK provides base relaxation.
        //
        // To switch models, change these constants:
        //   USE_SGS=true, SGS_TYPE="Smagorinsky" (or "WALE")
        //   Or set USE_SGS=false and pick COLLISION_TYPE below.
        std::shared_ptr<core::IDynamics> dynamics;

        const bool use_sgs = true;
        const double Cs = 0.12;  // Smagorinsky constant

        pipeline::SimulationBuilder<Lattice, backend::CpuOmp> builder(num_nodes);
        auto pdfs = builder.pdfs();
        auto macro = builder.macro();

        if (use_sgs) {
            dynamics::sgs::SmagorinskySgs smag(Cs);
            auto sgs_dyn = std::make_shared<dynamics::sgs::SgsDecorator<Lattice, dynamics::sgs::SmagorinskySgs>>(
                pdfs, macro, tau, Nx, Ny, Nz, smag, false, false, true);
            dynamics = sgs_dyn;
            kp::io::message("Collision: SgsDecorator(BGK) + Smagorinsky (Cs=" + std::to_string(Cs) + ")");
        } else {
            // For high-Re without SGS, use Regularized for stability
            dynamics = std::make_shared<dynamics::relaxation::RegularizedDynamics<Lattice>>(
                pdfs, macro, omega, Nx, Ny, Nz, false, false, true);
            kp::io::message("Collision: Regularized (no SGS)");
        }

        // =========================================================================
        // 7. SimulationBuilder
        // =========================================================================
        
        builder.with_omega(omega).with_grid(Nx, Ny, Nz)
               .with_index_lists(std::make_shared<domain::IndexLists>(prep.index_lists))
               .with_dynamics(dynamics);

        for (const auto& zd : prep.zones) {
            auto indices = prep.index_lists.get_nodes(zd.flag_type);
            if (indices.empty()) continue;

            if (zd.boundary_kind == "BounceBack") {
                builder.with_boundary_processor(
                    std::make_shared<boundaries::wall::BounceBack<Lattice>>(
                        pdfs, prep.flag_field, indices, Nx, Ny, Nz));
            } else if (zd.boundary_kind == "VelocityInlet") {
                core::Vector<core::real_t, 3> ut{
                    static_cast<core::real_t>(zd.velocity[0]),
                    static_cast<core::real_t>(zd.velocity[1]),
                    static_cast<core::real_t>(zd.velocity[2])};
                builder.with_boundary_processor(
                    std::make_shared<boundaries::inlet_outlet::velocity_inlet::NeeVelocityInlet<Lattice>>(
                        pdfs, macro, prep.flag_field, indices,
                        ut, Nx, Ny, Nz, 1, 0));
            } else if (zd.boundary_kind == "ConvectiveOutlet" || zd.boundary_kind == "ZeroGradientOutlet" || zd.boundary_kind == "ConvectiveOutflow") {
                builder.with_boundary_processor(
                    std::make_shared<boundaries::inlet_outlet::outflow::ConvectiveOutflow<Lattice>>(
                        pdfs, macro, prep.flag_field, indices,
                        Nx, Ny, Nz, -1, 0));
            }
        }

        // =========================================================================
        // 8. Observers
        // =========================================================================
        // Force coefficients on cylinder surface
        auto cyl_indices = std::vector<core::Index>(
            prep.index_lists.solid_bounce_back().begin(),
            prep.index_lists.solid_bounce_back().end());

        core::real_t D = static_cast<core::real_t>(D_phys);
        core::real_t span = Nz * dx_val;
        core::real_t A_ref = D * span;

        if (!cyl_indices.empty()) {
            core::Vector<core::real_t, 3> flow_dir{1, 0, 0};
            builder.with_periodic_observer(
                std::make_shared<observers::ForceCoefficients<Lattice>>(
                    pdfs, cyl_indices, 10,
                    args.output_dir() + "/force_coeffs.csv",
                    flow_dir, A_ref, static_cast<core::real_t>(u_lbm)), 10);
        }

        // Strouhal number (sliding-window zero crossing on Cl)
        auto st_observer = std::make_shared<observers::StrouhalNumber>(
            D, static_cast<core::real_t>(u_lbm), 10,
            args.output_dir() + "/strouhal.csv", 500);
        builder.with_periodic_observer(st_observer, 10);

        // Time-averaged field for RANS statistics (start after transient)
        core::Index avg_start = 20000; // Start averaging after flow develops
        auto time_avg = std::make_shared<observers::TimeAveragedField>(
            macro, Nx, Ny, Nz, 100, avg_start,
            args.output_dir() + "/rans_stats.csv",
            args.output_dir() + "/");
        builder.with_periodic_observer(time_avg, 100);

        builder.with_convergence_from_config(cfg);
        auto sim = builder.build();

        // =========================================================================
        // 9. Initialize PDFs
        // =========================================================================
        for (core::Index i = 0; i < num_nodes; ++i) {
            for (int q = 0; q < Lattice::Q; ++q) {
                pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                    dynamics::compute_feq<Lattice>(
                        q, core::RHO_0,
                        core::Vector<core::real_t, 3>{static_cast<core::real_t>(u_lbm), 0, 0});
            }
        }

        // =========================================================================
        // 10. Main loop — unified output
        // =========================================================================
        observers::ObserverOutput obs_out(args.output_dir());
        obs_out.register_vti("field");
        auto max_steps   = cfg.get_or<paramweave::ExecutionMaxstepsKey>(50000);
        auto log_interval = cfg.get_or<paramweave::ExecutionLogintervalKey>(500);

        kp::io::message("Starting main loop: " + std::to_string(max_steps) + " steps...");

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

                core::real_t ek = 0.0;
                for (core::Index i = 0; i < num_nodes; ++i) {
                    core::real_t ux = macro.ux(i), uy = macro.uy(i), uz = macro.uz(i);
                    ek += 0.5 * macro.rho(i) * (ux*ux + uy*uy + uz*uz);
                }

                kp::io::message("Step " + std::to_string(step)
                                + " KE=" + std::to_string(ek)
                                + " err=" + std::to_string(dynamics->last_error_mask()));
            }

            // Convergence check
            if (step > avg_start && step % 5000 == 0) {
                kp::io::message("[Averaging] " + std::to_string(step)
                                + " samples: " + std::to_string(time_avg->sample_count()));
            }
        }

        // Write final time-averaged fields
        time_avg->finalize();
        kp::io::message("Time-averaged fields written to " + args.output_dir() + "/");
        kp::io::message("Done.");

    } catch (const std::exception& e) {
        kp::io::error(e.what());
        return 1;
    }
    return 0;
}
