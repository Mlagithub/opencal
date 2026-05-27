#include <gtest/gtest.h>
#include <OpenCAL/discrete/core/substate.hpp>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

TEST(SubstateTest, AllocationAndInit) {
    Domain2D d(10, 10);
    Substate<int, 2> s(&d);

    EXPECT_EQ(s.getCurrentBuffer().size(), 144);

    s.init(5);
    EXPECT_EQ(s.get(0), 5);
    EXPECT_EQ(s.get(143), 5);

    s.init(Coordinate2D(5, 5), 42);
    auto idx = d.getIndexFlat(Coordinate2D(5, 5)).value();
    EXPECT_EQ(s.get(idx), 42);
}

TEST(SubstateTest, DoubleBuffering) {
    Domain1D d(5);
    Substate<int, 1> s(&d);

    s.init(0);
    
    // Set 'next' state
    s.set(2, 99);
    
    // Current should still be 0
    EXPECT_EQ(s.get(2), 0);

    // After update, current should be 99
    s.update();
    EXPECT_EQ(s.get(2), 99);
}

TEST(SubstateTest, NullDomainThrows) {
    using Substate2Di = Substate<int, 2>;
    EXPECT_THROW(Substate2Di s(nullptr), std::invalid_argument);
}
