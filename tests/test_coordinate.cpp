#include <gtest/gtest.h>
#include <OpenCAL/discrete/core/coordinate.hpp>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

TEST(CoordinateTest, Construction) {
    Coordinate2D c1;
    EXPECT_EQ(c1[0], 0);
    EXPECT_EQ(c1[1], 0);

    Coordinate2D c2(3, 4);
    EXPECT_EQ(c2[0], 3);
    EXPECT_EQ(c2[1], 4);

    Coordinate3D c3(1, 2, 3);
    EXPECT_EQ(c3[0], 1);
    EXPECT_EQ(c3[1], 2);
    EXPECT_EQ(c3[2], 3);
}

TEST(CoordinateTest, Equality) {
    Coordinate2D c1(1, 2);
    Coordinate2D c2(1, 2);
    Coordinate2D c3(2, 1);

    EXPECT_TRUE(c1 == c2);
    EXPECT_FALSE(c1 == c3);
    EXPECT_TRUE(c1 != c3);
}

TEST(CoordinateTest, Arithmetic) {
    Coordinate2D c1(1, 2);
    Coordinate2D c2(3, 4);

    Coordinate2D c3 = c1 + c2;
    EXPECT_EQ(c3[0], 4);
    EXPECT_EQ(c3[1], 6);

    Coordinate2D c4 = c2 - c1;
    EXPECT_EQ(c4[0], 2);
    EXPECT_EQ(c4[1], 2);

    c1 += c2;
    EXPECT_EQ(c1[0], 4);
    EXPECT_EQ(c1[1], 6);

    c1 -= Coordinate2D(1, 1);
    EXPECT_EQ(c1[0], 3);
    EXPECT_EQ(c1[1], 5);
}
