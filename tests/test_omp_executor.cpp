#include <gtest/gtest.h>
#include <OpenCAL/OpenCAL.hpp>

using namespace OpenCAL;

#ifdef _OPENMP

TEST(OmpExecutorTest, ParallelExecutionConsistency) {
    auto domain = std::make_unique<Domain2D>(100, 100);
    auto neighborhood = PredefinedNeighborhoods::createMoore2D();
    const Domain2D* raw_domain = domain.get();
    
    Model2D model(std::move(domain), neighborhood, BoundaryCondition::Toroidal);
    auto substate = std::make_shared<Substate<int, 2>>(raw_domain);
    substate->init(0);
    model.addSubstate(substate);
    
    // Simple rule: increment cell if it is even, otherwise add 2. Just a deterministic operation.
    model.addTransitionFunction([substate](Model2D* m, const Coordinate2D& coord) {
        auto idx = m->getDomain()->getIndexFlat(coord).value();
        int current = substate->get(idx);
        substate->set(idx, current + 1);
    });

    OmpExecutor<2> executor(&model);
    Simulation2D sim(std::make_unique<OmpExecutor<2>>(&model)); // Need unique_ptr, so let's do that
    
    auto executor_ptr = std::make_unique<OmpExecutor<2>>(&model);
    Simulation2D sim_real(std::move(executor_ptr));
    sim_real.run(10);
    
    // Check results
    for (int r = 0; r < 100; ++r) {
        for (int c = 0; c < 100; ++c) {
            auto idx = raw_domain->getIndexFlat(Coordinate2D(r, c)).value();
            EXPECT_EQ(substate->get(idx), 10);
        }
    }
}

TEST(OmpExecutorTest, ParallelActiveCellsConsistency) {
    auto domain = std::make_unique<Domain2D>(20, 20);
    auto neighborhood = PredefinedNeighborhoods::createVonNeumann2D();
    const Domain2D* raw_domain = domain.get();
    
    Model2D model(std::move(domain), neighborhood, BoundaryCondition::Toroidal, OptimizationStrategy::ActiveCellsOmp);
    auto substate = std::make_shared<Substate<int, 2>>(raw_domain);
    substate->init(0);
    
    auto tracker = model.getActiveCellsTracker();
    tracker->add(Coordinate2D(5, 5));
    tracker->update();
    
    model.addSubstate(substate);
    
    model.addTransitionFunction([substate](Model2D* m, const Coordinate2D& coord) {
        auto idx = m->getDomain()->getIndexFlat(coord).value();
        int current = substate->get(idx);
        substate->set(idx, current + 1);
        
        if (m->getActiveCellsTracker()) {
            m->getActiveCellsTracker()->add(coord);
        }
    });

    auto executor_ptr = std::make_unique<OmpActiveCellsExecutor<2>>(&model);
    Simulation2D sim_real(std::move(executor_ptr));
    sim_real.run(5);
    
    // The cell (5,5) should have 5, and it should be the only one active, or it should activate others if we added neighbors
    // Here we just added 'coord' itself to active cells, so it stays active.
    auto idx = raw_domain->getIndexFlat(Coordinate2D(5, 5)).value();
    EXPECT_EQ(substate->get(idx), 5);
}

#endif // _OPENMP
