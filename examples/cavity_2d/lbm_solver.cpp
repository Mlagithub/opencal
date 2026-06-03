#include <OpenCAL/lbm/io/logger.hpp>
#include <OpenCAL/lbm/io/config.hpp>
#include <OpenCAL/lbm/core/lattice/D2Q9.hpp>
#include <OpenCAL/lbm/domain/field.hpp>
#include <OpenCAL/lbm/domain/index_lists.hpp>
#include <OpenCAL/lbm/dynamics/collision/bgk.hpp>
#include <OpenCAL/lbm/boundaries/bounce_back.hpp>
#include <OpenCAL/lbm/boundaries/zou_he.hpp>
#include <OpenCAL/lbm/pipeline/scheduler.hpp>
#include <OpenCAL/lbm/pipeline/convergence_monitor.hpp>
#include <OpenCAL/lbm/backend/cpu_serial.hpp>
#include <OpenCAL/lbm/io/exporter.hpp>
#include <OpenCAL/lbm/observers/point_probe.hpp>
#include <string>

int main() {
    using namespace opencal::lbm;

    // 1. Initialize Logger
    io::init_lbm_logger("cavity_2d.log");
    kp::io::message("Starting LBM 2D Cavity Solver...");

    try {
        // 2. Load Configuration
        io::LBMConfig lbm_config;
        lbm_config.load("config.yaml");

        auto Re = lbm_config.get<paramweave::PhysicsReKey>();
        auto Nx = lbm_config.get<paramweave::DomainSizexKey>();
        auto Ny = lbm_config.get<paramweave::DomainSizeyKey>();

        kp::io::message("Reynolds Number: " + std::to_string(Re));
        kp::io::message("Grid Resolution: " + std::to_string(Nx) + "x" + std::to_string(Ny));

        double u_lbm = lbm_config.get_or<paramweave::PhysicsLatticevelocityKey>(0.05);
        double nu_lbm = u_lbm * Nx / Re;
        double tau = 3.0 * nu_lbm + 0.5;
        double omega = 1.0 / tau;

        kp::io::message("Lattice tau: " + std::to_string(tau) + " omega: " + std::to_string(omega));

        // 3. Setup Domain & Fields
        core::Index num_nodes = Nx * Ny;
        domain::PdfField<core::lattice::D2Q9> pdfs(num_nodes);
        domain::MacroField macro(num_nodes);
        domain::IndexLists index_lists;
        
        // 4. Node Classification
        for(int64_t y=0; y<Ny; ++y) {
            for(int64_t x=0; x<Nx; ++x) {
                int64_t idx = y * Nx + x;
                if (y == Ny - 1 && x > 0 && x < Nx - 1) {
                    index_lists.add_node(idx, domain::NodeFlag::FLUID);
                    index_lists.add_node(idx, domain::NodeFlag::INLET_ZOUHE);
                } else if (x == 0 || x == Nx - 1 || y == 0 || y == Ny - 1) {
                    index_lists.add_node(idx, domain::NodeFlag::SOLID_BOUNCE_BACK);
                } else {
                    index_lists.add_node(idx, domain::NodeFlag::FLUID);
                }
            }
        }

        // 5. Initialize Dynamics & Boundaries
        dynamics::collision::BgkDynamics<core::lattice::D2Q9> bgk(pdfs, macro, omega, Nx, Ny);
        boundaries::ZouHeVelocityNorth<core::lattice::D2Q9> zouhe(pdfs, macro, u_lbm, 0.0, Nx, Ny);
        boundaries::BounceBack<core::lattice::D2Q9> bounce_back(pdfs, Nx, Ny);

        pipeline::Scheduler scheduler(index_lists, bgk);
        scheduler.add_boundary(&bounce_back, domain::NodeFlag::SOLID_BOUNCE_BACK);
        scheduler.add_boundary(&zouhe, domain::NodeFlag::INLET_ZOUHE);

        pipeline::ConvergenceMonitor monitor(macro);

        // Setup Observers
        core::Index center_idx = (Ny / 2) * Nx + (Nx / 2);
        observers::PointProbe center_probe(macro, center_idx, 10, "center_probe.csv");
        scheduler.add_observer(&center_probe);

        // Setup IO Exporter
        io::Exporter vtk_exporter(macro, Nx, Ny);

        // 6. Execution Backend (Currently implicitly serial inside the components)
        
        // Initialize PDFs to equilibrium
        for(core::Index idx = 0; idx < num_nodes; ++idx) {
            for(int q = 0; q < core::lattice::D2Q9::Q; ++q) {
                core::real_t feq = dynamics::compute_feq<core::lattice::D2Q9>(q, 1.0, 0.0, 0.0);
                pdfs.f(idx, q, 0) = feq;
                pdfs.f(idx, q, 1) = feq;
            }
        }

        // 7. Main Loop
        auto max_steps = lbm_config.get_or<paramweave::ExecutionMaxstepsKey>(1000);
        auto log_interval = lbm_config.get_or<paramweave::ExecutionLogintervalKey>(100);
        auto convergence_threshold = lbm_config.get_or<paramweave::ExecutionConvergencetoleranceKey>(1e-6);

        for(int64_t step = 0; step < max_steps; ++step) {
            scheduler.execute_step();
            
            if (step > 100 && monitor.check(convergence_threshold)) {
                kp::io::message("Converged at step " + std::to_string(step));
                break;
            }

            if (step % log_interval == 0) {
                vtk_exporter.write_vtk("cavity_2d_step_" + std::to_string(step) + ".vtk", true);

                kp::io::message("Step " + std::to_string(step) + " running...");
            }
        }
        vtk_exporter.write_vtk("cavity_2d_final.vtk", true);
        kp::io::message("Simulation finished normally.");

    } catch (const std::exception& e) {
        kp::io::error(std::string("Fatal error: ") + e.what());
        return 1;
    }
    return 0;
}
