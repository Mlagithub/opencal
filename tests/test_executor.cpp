#include <gtest/gtest.h>
#include <OpenCAL/execution/executor.hpp>
#include <OpenCAL/core/substate.hpp>

using namespace OpenCAL;

TEST(ExecutorTest, SerialExecutorRuns) {
    auto domain = std::make_unique<Domain1D>(10);
    auto neighborhood = Neighborhood<1>({Coordinate1D(0)}); // Only itself
    const Domain1D* raw_domain = domain.get();
    
    Model1D model(std::move(domain), neighborhood);
    auto substate = std::make_shared<Substate<int, 1>>(raw_domain);
    substate->init(1);
    model.addSubstate(substate);
    
    // Transition function: add 1 to itself
    model.addTransitionFunction([substate](Model1D* m, const Coordinate1D& coord) {
        auto idx = m->getDomain()->getIndexFlat(coord).value();
        int val = substate->get(idx);
        substate->set(idx, val + 1);
    });

    SerialExecutor<1> executor(&model);
    
    // Run for 5 steps
    executor.run(5);
    
    // Initial was 1, plus 5 steps of adding 1 = 6
    EXPECT_EQ(substate->get(0), 6);
    EXPECT_EQ(substate->get(9), 6);
}

TEST(ExecutorTest, SerialActiveCellsExecutorRuns) {
    auto domain = std::make_unique<Domain1D>(10);
    auto neighborhood = Neighborhood<1>({Coordinate1D(0)});
    const Domain1D* raw_domain = domain.get();
    
    Model1D model(std::move(domain), neighborhood, BoundaryCondition::Flat, OptimizationStrategy::ActiveCellsNaive);
    auto substate = std::make_shared<Substate<int, 1>>(raw_domain);
    substate->init(0);
    model.addSubstate(substate);
    
    // Transition function: add 1 to itself
    model.addTransitionFunction([substate](Model1D* m, const Coordinate1D& coord) {
        auto idx = m->getDomain()->getIndexFlat(coord).value();
        int val = substate->get(idx);
        substate->set(idx, val + 1);
        
        // Remove from active cells if value reaches 3
        if (val + 1 >= 3) {
            m->getActiveCellsTracker()->remove(coord);
        }
    });

    // Manually add cell 5 to active cells initially
    model.getActiveCellsTracker()->add(Coordinate1D(5));
    model.getActiveCellsTracker()->update(); // Apply the addition
    
    SerialActiveCellsExecutor<1> executor(&model);
    
    // Run for 5 steps. It should stop adding at 3 because it removes itself.
    executor.run(5);
    
    EXPECT_EQ(substate->get(0), 0); // Never active
    EXPECT_EQ(substate->get(5), 3); // Active, stopped at 3
}
