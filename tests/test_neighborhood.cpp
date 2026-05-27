#include <gtest/gtest.h>
#include <OpenCAL/discrete/core/neighborhood.hpp>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

TEST(NeighborhoodTest, CustomNeighborhood) {
    Neighborhood2D n;
    EXPECT_EQ(n.size(), 0);

    n.addNeighbor(Coordinate2D(0, 0));
    n.addNeighbor(Coordinate2D(1, 0));

    EXPECT_EQ(n.size(), 2);
    EXPECT_EQ(n.getOffset(1), Coordinate2D(1, 0));
}

TEST(NeighborhoodTest, PredefinedVonNeumann2D) {
    auto n = PredefinedNeighborhoods::createVonNeumann2D();
    EXPECT_EQ(n.size(), 5);
    EXPECT_EQ(n.getOffset(0), Coordinate2D(0, 0)); // Center is typically index 0
}

TEST(NeighborhoodTest, PredefinedMoore2D) {
    auto n = PredefinedNeighborhoods::createMoore2D();
    EXPECT_EQ(n.size(), 9);
}

TEST(NeighborhoodTest, PredefinedVonNeumann3D) {
    auto n = PredefinedNeighborhoods::createVonNeumann3D();
    EXPECT_EQ(n.size(), 7);
}
