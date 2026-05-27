#include <gtest/gtest.h>
#include <OpenCAL/discrete/control/simulation.hpp>
#include <OpenCAL/discrete/core/substate.hpp>
#include <OpenCAL/discrete/execution/executor.hpp>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

TEST(SimulationTest, StepControlAndHooks) {
    auto domain = std::make_unique<Domain1D>(10);
    auto neighborhood = Neighborhood<1>({Coordinate1D(0)});
    const Domain1D* raw_domain = domain.get();
    
    Model1D model(std::move(domain), neighborhood);
    auto substate = std::make_shared<Substate<int, 1>>(raw_domain);
    substate->init(0);
    model.addSubstate(substate);
    
    auto rule = [substate](Model1D* m, std::size_t idx) {
        (void)m;
        substate->set(idx, substate->get(idx) + 1);
    };

    auto executor = std::make_unique<SerialExecutor<1>>(&model);
    Simulation<SerialExecutor<1>> sim(std::move(executor));
    
    int pre_steps = 0;
    int post_steps = 0;

    sim.setPreStepHook([&pre_steps](int) { pre_steps++; });
    sim.setPostStepHook([&post_steps](int) { post_steps++; });
    
    // Stop at step 3
    sim.setStopCondition([](int step) { return step >= 3; });
    
    sim.run(10, rule); // Ask for 10 steps, but condition should stop at 3
    
    EXPECT_EQ(sim.getCurrentStep(), 3);
    EXPECT_EQ(pre_steps, 3);
    EXPECT_EQ(post_steps, 3);
    EXPECT_EQ(substate->get(*raw_domain->getIndexFlat(Coordinate1D(0))), 3); // 3 steps executed
}
