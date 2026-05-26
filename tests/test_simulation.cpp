#include <gtest/gtest.h>
#include <OpenCAL/control/simulation.hpp>
#include <OpenCAL/core/substate.hpp>

using namespace OpenCAL;

TEST(SimulationTest, StepControlAndHooks) {
    auto domain = std::make_unique<Domain1D>(10);
    auto neighborhood = Neighborhood<1>({Coordinate1D(0)});
    const Domain1D* raw_domain = domain.get();
    
    Model1D model(std::move(domain), neighborhood);
    auto substate = std::make_shared<Substate<int, 1>>(raw_domain);
    substate->init(0);
    model.addSubstate(substate);
    
    model.addTransitionFunction([substate](Model1D* m, const Coordinate1D& coord) {
        auto idx = m->getDomain()->getIndexFlat(coord).value();
        substate->set(idx, substate->get(idx) + 1);
    });

    auto executor = std::make_unique<SerialExecutor<1>>(&model);
    Simulation1D sim(std::move(executor));
    
    int pre_steps = 0;
    int post_steps = 0;

    sim.setPreStepHook([&pre_steps](int) { pre_steps++; });
    sim.setPostStepHook([&post_steps](int) { post_steps++; });
    
    // Stop at step 3
    sim.setStopCondition([](int step) { return step >= 3; });
    
    sim.run(10); // Ask for 10 steps, but condition should stop at 3
    
    EXPECT_EQ(sim.getCurrentStep(), 3);
    EXPECT_EQ(pre_steps, 3);
    EXPECT_EQ(post_steps, 3);
    EXPECT_EQ(substate->get(0), 3); // 3 steps executed
}
