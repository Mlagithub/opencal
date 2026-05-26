#include <gtest/gtest.h>
#include <OpenCAL/core/domain.hpp>

using namespace OpenCAL;

TEST(DomainTest, SizeCalculation) {
    Domain2D d2(10, 20);
    EXPECT_EQ(d2.size(), 200);
    EXPECT_EQ(d2.getExtent(0), 10);
    EXPECT_EQ(d2.getExtent(1), 20);

    Domain3D d3(5, 5, 5);
    EXPECT_EQ(d3.size(), 125);
}

TEST(DomainTest, FlatIndexMapping) {
    Domain2D d(10, 10);
    
    // In bounds
    auto idx1 = d.getIndexFlat(Coordinate2D(2, 5));
    ASSERT_TRUE(idx1.has_value());
    EXPECT_EQ(idx1.value(), 25);

    auto idx2 = d.getIndexFlat(Coordinate2D(0, 0));
    ASSERT_TRUE(idx2.has_value());
    EXPECT_EQ(idx2.value(), 0);

    auto idx3 = d.getIndexFlat(Coordinate2D(9, 9));
    ASSERT_TRUE(idx3.has_value());
    EXPECT_EQ(idx3.value(), 99);

    // Out of bounds
    EXPECT_FALSE(d.getIndexFlat(Coordinate2D(-1, 5)).has_value());
    EXPECT_FALSE(d.getIndexFlat(Coordinate2D(10, 5)).has_value());
    EXPECT_FALSE(d.getIndexFlat(Coordinate2D(5, 10)).has_value());
}

TEST(DomainTest, ToroidalIndexMapping) {
    Domain2D d(10, 10);
    
    // In bounds (same as flat)
    EXPECT_EQ(d.getIndexToroidal(Coordinate2D(2, 5)), 25);
    EXPECT_EQ(d.getIndexToroidal(Coordinate2D(0, 0)), 0);

    // Out of bounds wrapped
    EXPECT_EQ(d.getIndexToroidal(Coordinate2D(-1, 5)), 95); // row -1 -> 9, 9*10 + 5 = 95
    EXPECT_EQ(d.getIndexToroidal(Coordinate2D(10, 5)), 5);  // row 10 -> 0, 0*10 + 5 = 5
    EXPECT_EQ(d.getIndexToroidal(Coordinate2D(2, -1)), 29); // col -1 -> 9, 2*10 + 9 = 29
    EXPECT_EQ(d.getIndexToroidal(Coordinate2D(-2, -2)), 88);// row -2->8, col -2->8 => 88
    EXPECT_EQ(d.getIndexToroidal(Coordinate2D(11, 11)), 11);// row 11->1, col 11->1 => 11
}

TEST(DomainTest, BoundaryConditionEnum) {
    Domain2D d(10, 10);
    Coordinate2D coord(-1, -1);

    EXPECT_FALSE(d.getIndex(coord, BoundaryCondition::Flat).has_value());
    EXPECT_EQ(d.getIndex(coord, BoundaryCondition::Toroidal).value(), 99);
}
