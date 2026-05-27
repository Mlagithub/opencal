/**
 * SciddicaT - A simplified debris flow simulation (Toy model).
 *
 * This is the OpenCAL++ port of the classic sciddicaT cellular automaton,
 * which simulates superficial flow over a Digital Elevation Model (DEM).
 *
 * Algorithm:
 *   1. Flow computation: For each cell whose debris height h > epsilon,
 *      determine outflows to Von Neumann neighbors using the "minimization
 *      of differences" algorithm.
 *   2. Width update: Update debris heights based on computed outflows
 *      (inflows from neighbors minus outflows to neighbors).
 *   3. Steering: Reset flow substates to zero after each step.
 *
 * Data:
 *   - dem.txt:    610x496 Digital Elevation Model (terrain altitude)
 *   - source.txt: 610x496 Initial debris source (debris thickness)
 */

#include <iostream>
#include <chrono>
#include <filesystem>
#include <OpenCAL/OpenCAL.hpp>
#include <OpenCAL/discrete/models/SciddicaT.hpp>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

// ---- Configuration ----
constexpr int ROWS = 610;
constexpr int COLS = 496;
constexpr double P_R = 0.5;
constexpr double P_EPSILON = 0.001;
constexpr int STEPS = 4000;
constexpr int NUMBER_OF_OUTFLOWS = 4;

int main(int argc, char** argv) {
    std::cout << "=== SciddicaT (OpenCAL++) ===" << std::endl;

    // ---- Resolve data paths ----
    // Data files are in the repo's tests/testData/sciddicaT-data/ directory.
    // We search relative to the executable or use a command-line override.
    std::string data_dir = "./testData/sciddicaT-data";
    std::string output_path = "./sciddicaT_output.txt";
    int steps = STEPS;

    if (argc >= 2) data_dir = argv[1];
    if (argc >= 3) steps = std::atoi(argv[2]);
    if (argc >= 4) output_path = argv[3];

    std::string dem_path = data_dir + "/dem.txt";
    std::string source_path = data_dir + "/source.txt";

    std::cout << "DEM:    " << dem_path << std::endl;
    std::cout << "Source: " << source_path << std::endl;
    std::cout << "Steps:  " << steps << std::endl;

    // ---- 1. Domain & Neighborhood ----
    auto domain = std::make_unique<Domain2D>(ROWS, COLS);
    const Domain2D* raw_domain = domain.get();
    auto neighborhood = PredefinedNeighborhoods::createVonNeumann2D();

    Model2D model(std::move(domain), neighborhood, BoundaryCondition::Toroidal);

    // ---- 2. Substates ----
    // z: terrain altitude (DEM), h: debris thickness
    // f[0..3]: outflows to the 4 Von Neumann neighbors
    auto z = std::make_shared<Substate<double, 2>>(raw_domain);
    auto h = std::make_shared<Substate<double, 2>>(raw_domain);
    std::array<std::shared_ptr<Substate<double, 2>>, NUMBER_OF_OUTFLOWS> f;
    for (int n = 0; n < NUMBER_OF_OUTFLOWS; ++n) {
        f[n] = std::make_shared<Substate<double, 2>>(raw_domain);
        f[n]->init(0.0);
    }

    // Load data
    std::cout << "Loading data..." << std::endl;
    loadSubstate2D(*z, *raw_domain, dem_path);
    loadSubstate2D(*h, *raw_domain, source_path);

    // Simulation initialization: subtract debris height from terrain altitude
    // where source exists (h > 0), so z represents the base elevation.
    for (int i = 0; i < ROWS; ++i) {
        for (int j = 0; j < COLS; ++j) {
            auto idx = raw_domain->getIndexFlat(Coordinate2D(i, j)).value();
            double hv = h->get(idx);
            if (hv > 0.0) {
                double zv = z->get(idx);
                z->setCurrentUnsafe(idx, zv - hv);
                z->set(idx, zv - hv);
            }
        }
    }

    // Register substates
    model.addSubstate(z);
    model.addSubstate(h);
    for (int n = 0; n < NUMBER_OF_OUTFLOWS; ++n) {
        model.addSubstate(f[n]);
    }

    // 3a. Flow computation & 3b. Width (debris height) update
    OpenCAL::Models::Discrete::SciddicaT::Parameters<double> params{P_R, P_EPSILON};
    OpenCAL::Models::Discrete::SciddicaT::State<double> state{z, h, f};
    
    OpenCAL::Models::Discrete::SciddicaT::FlowRule<double> rule_flow{&state, &params};
    OpenCAL::Models::Discrete::SciddicaT::WidthRule<double> rule_width{&state};

    // ---- 4. Setup Executor and Simulation ----
    auto executor = std::make_unique<OmpExecutor<2>>(&model);
    Simulation<OmpExecutor<2>> sim(std::move(executor));

    // Steering: reset flow substates to 0 after each step
    sim.setPostStepHook([&](int step) {
        // After updateSubstates, reset flow buffers for next step
        for (int n = 0; n < NUMBER_OF_OUTFLOWS; ++n) {
            f[n]->init(0.0);
        }
        if (step % 100 == 0) {
            std::cout << "Step " << step << " / " << steps << std::endl;
        }
    });

    // ---- 5. Run ----
    std::cout << "Running simulation..." << std::endl;
    auto t_start = std::chrono::high_resolution_clock::now();
    
    // Execute the rules sequentially
    sim.run(steps, rule_flow, rule_width);
    
    auto t_end = std::chrono::high_resolution_clock::now();

    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    std::cout << "Simulation completed in " << elapsed << " seconds." << std::endl;

    // ---- 6. Save output ----
    std::cout << "Saving output to " << output_path << std::endl;
    saveSubstate2D(*h, *raw_domain, output_path);

    std::cout << "Done." << std::endl;
    return 0;
}
