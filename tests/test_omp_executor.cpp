#include <gtest/gtest.h>
#include <OpenCAL/OpenCAL.hpp>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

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
    auto rule = [substate](Model2D* m, std::size_t idx) {
        (void)m;
        int current = substate->get(idx);
        substate->set(idx, current + 1);
    };

    auto executor_ptr = std::make_unique<OmpExecutor<2>>(&model);
    Simulation<OmpExecutor<2>> sim_real(std::move(executor_ptr));
    sim_real.run(10, rule);
    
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
    
    Model2D model(std::move(domain), neighborhood, BoundaryCondition::Toroidal);
    
    auto tracker_ptr = std::make_unique<ActiveCellsOmp<2>>(raw_domain);
    auto tracker = tracker_ptr.get();
    model.setActiveCellsTracker(std::move(tracker_ptr));
    
    auto substate = std::make_shared<Substate<int, 2>>(raw_domain);
    substate->init(0);
    
    tracker->add(*raw_domain->getIndexFlat(Coordinate2D(5, 5)));
    tracker->update();
    
    model.addSubstate(substate);
    
    auto rule = [substate](Model2D* m, std::size_t idx) {
        int current = substate->get(idx);
        substate->set(idx, current + 1);
        
        if (m->getActiveCellsTracker()) {
            m->getActiveCellsTracker()->add(idx);
        }
    };

    auto executor_ptr = std::make_unique<OmpActiveCellsExecutor<2>>(&model);
    Simulation<OmpActiveCellsExecutor<2>> sim_real(std::move(executor_ptr));
    sim_real.run(5, rule);
    
    // The cell (5,5) should have 5, and it should be the only one active, or it should activate others if we added neighbors
    // Here we just added 'coord' itself to active cells, so it stays active.
    auto idx = raw_domain->getIndexFlat(Coordinate2D(5, 5)).value();
    EXPECT_EQ(substate->get(idx), 5);
}

#endif // _OPENMP
