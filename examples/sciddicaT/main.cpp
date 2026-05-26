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

using namespace OpenCAL;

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

    // ---- 3. Transition Functions ----

    // 3a. Flow computation (minimization of differences)
    model.addTransitionFunction([&](Model2D* m, const Coordinate2D& coord) {
        auto idx = m->getDomain()->getIndexToroidal(coord);
        double h_val = h->get(idx);

        if (h_val <= P_EPSILON)
            return;

        // sizeof_X = neighborhood size (5 for Von Neumann including center)
        int sizeof_X = static_cast<int>(m->getNeighborhood().size());

        bool eliminated_cells[5] = {false, false, false, false, false};
        double u[5];

        double mass = h_val - P_EPSILON;
        u[0] = z->get(idx) + P_EPSILON;

        for (int n = 1; n < sizeof_X; ++n) {
            auto neighbor_coord = coord + m->getNeighborhood().getOffset(n);
            auto n_idx = m->getDomain()->getIndex(neighbor_coord, m->getBoundaryCondition());
            if (n_idx) {
                u[n] = z->get(*n_idx) + h->get(*n_idx);
            } else {
                u[n] = u[0]; // fallback
                eliminated_cells[n] = true;
            }
        }

        // Minimization of differences algorithm
        bool again;
        do {
            again = false;
            double average = mass;
            int cells_count = 0;

            for (int n = 0; n < sizeof_X; ++n) {
                if (!eliminated_cells[n]) {
                    average += u[n];
                    cells_count++;
                }
            }

            if (cells_count != 0)
                average /= cells_count;

            for (int n = 0; n < sizeof_X; ++n) {
                if ((average <= u[n]) && (!eliminated_cells[n])) {
                    eliminated_cells[n] = true;
                    again = true;
                }
            }
        } while (again);

        // Compute outflows
        double average = mass;
        int cells_count = 0;
        for (int n = 0; n < sizeof_X; ++n) {
            if (!eliminated_cells[n]) {
                average += u[n];
                cells_count++;
            }
        }
        if (cells_count != 0)
            average /= cells_count;

        for (int n = 1; n < sizeof_X; ++n) {
            if (eliminated_cells[n])
                f[n - 1]->set(idx, 0.0);
            else
                f[n - 1]->set(idx, (average - u[n]) * P_R);
        }
    });

    // 3b. Width (debris height) update
    model.addTransitionFunction([&](Model2D* m, const Coordinate2D& coord) {
        auto idx = m->getDomain()->getIndexToroidal(coord);
        int sizeof_X = static_cast<int>(m->getNeighborhood().size());

        double h_next = h->get(idx);

        for (int n = 1; n < sizeof_X; ++n) {
            auto neighbor_coord = coord + m->getNeighborhood().getOffset(n);
            auto n_idx = m->getDomain()->getIndex(neighbor_coord, m->getBoundaryCondition());

            // Inflow from neighbor n (their outflow in the opposite direction)
            // Von Neumann offsets: 1=N, 2=W, 3=E, 4=S
            // Opposite:            4=S, 3=E, 2=W, 1=N
            // So neighbor_n's outflow towards us = f[NUMBER_OF_OUTFLOWS - n]
            double inflow = 0.0;
            if (n_idx) {
                inflow = f[NUMBER_OF_OUTFLOWS - n]->get(*n_idx);
            }
            double outflow = f[n - 1]->get(idx);

            h_next += inflow - outflow;
        }

        h->set(idx, h_next);
    });

    // ---- 4. Setup Executor and Simulation ----
    auto executor = std::make_unique<OmpExecutor<2>>(&model);
    Simulation2D sim(std::move(executor));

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
    sim.run(steps);
    auto t_end = std::chrono::high_resolution_clock::now();

    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    std::cout << "Simulation completed in " << elapsed << " seconds." << std::endl;

    // ---- 6. Save output ----
    std::cout << "Saving output to " << output_path << std::endl;
    saveSubstate2D(*h, *raw_domain, output_path);

    std::cout << "Done." << std::endl;
    return 0;
}
