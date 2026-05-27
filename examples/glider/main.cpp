#include <iostream>
#include <OpenCAL/OpenCAL.hpp>
#include <OpenCAL/discrete/models/GameOfLife.hpp>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

int main() {
    std::cout << "Starting Glider (OpenCAL++)" << std::endl;

    // 1. Define the Domain (e.g., 20x20 grid)
    auto domain = std::make_unique<Domain2D>(20, 20);
    const Domain2D* raw_domain = domain.get();

    // 2. Define Neighborhood (Moore for Game of Life)
    auto neighborhood = PredefinedNeighborhoods::createMoore2D();

    // 3. Create the Model
    Model2D model(std::move(domain), neighborhood, BoundaryCondition::Toroidal);

    // Provide an ActiveCellsTracker for the optimization strategy
    auto tracker_ptr = std::make_unique<ActiveCellsNaive<2>>(raw_domain);
    auto tracker = tracker_ptr.get();
    model.setActiveCellsTracker(std::move(tracker_ptr));

    // 4. Create and initialize Substate
    auto grid = std::make_shared<Substate<int, 2>>(raw_domain);
    grid->init(0);

    // Glider pattern
    grid->init(Coordinate2D(1, 2), 1);
    grid->init(Coordinate2D(2, 3), 1);
    grid->init(Coordinate2D(3, 1), 1);
    grid->init(Coordinate2D(3, 2), 1);
    grid->init(Coordinate2D(3, 3), 1);
    
    // Manually register initial active cells (the glider AND its neighbors, or simply add all cells initially)
    for (int r = 0; r < 20; ++r) {
        for (int c = 0; c < 20; ++c) {
            auto idx_opt = raw_domain->getIndexFlat(Coordinate2D(r, c));
            if (idx_opt) tracker->add(*idx_opt);
        }
    }
    tracker->update();

    model.addSubstate(grid);

    // 5. Define Transition Function (Game of Life rules)
    OpenCAL::Models::Discrete::GameOfLife::State<2> state{grid};
    OpenCAL::Models::Discrete::GameOfLife::TransitionRule<2> gol_rule{&state};

    // 6. Setup Executor and Controller
    auto executor = std::make_unique<SerialActiveCellsExecutor<2>>(&model);
    Simulation<SerialActiveCellsExecutor<2>> sim(std::move(executor));

    // Optional: hook to print the grid
    sim.setPostStepHook([&grid, raw_domain](int step) {
        if (step % 5 == 0) { // Print every 5 steps
            std::cout << "Step: " << step << std::endl;
            // Simple print
            for (int r = 0; r < raw_domain->getExtent(0); ++r) {
                for (int c = 0; c < raw_domain->getExtent(1); ++c) {
                    auto idx = raw_domain->getIndexFlat(Coordinate2D(r, c)).value();
                    std::cout << (grid->get(idx) ? "O" : ".") << " ";
                }
                std::cout << "\n";
            }
            std::cout << std::endl;
        }
    });

    // 7. Run Simulation
    sim.run(20, gol_rule);

    return 0;
}
