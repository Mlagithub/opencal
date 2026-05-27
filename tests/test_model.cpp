#include <gtest/gtest.h>
#include <OpenCAL/discrete/core/model.hpp>
#include <OpenCAL/discrete/core/substate.hpp>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

TEST(ModelTest, SubstateUpdatePipeline) {
    auto domain = std::make_unique<Domain2D>(10, 10);
    auto neighborhood = PredefinedNeighborhoods::createVonNeumann2D();
    
    // We must pass the raw pointer of domain to substate before moving it into Model.
    // However, it's safer to create the domain, hold a pointer, or let Model own it.
    // Since Substate doesn't take ownership, we just pass the raw pointer.
    const Domain2D* raw_domain = domain.get();
    
    Model2D model(std::move(domain), neighborhood);
    
    auto substate = std::make_shared<Substate<int, 2>>(raw_domain);
    substate->init(0);
    
    model.addSubstate(substate);
    
    substate->set(5, 42);
    EXPECT_EQ(substate->get(5), 0); // Not updated yet
    
    model.updateSubstates();
    
    EXPECT_EQ(substate->get(5), 42); // Updated via Model pipeline
}
