#include <gtest/gtest.h>
#include <OpenCAL/discrete/core/domain.hpp>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

TEST(DomainTest, SizeCalculation) {
    Domain2D d2(10, 20); // memory 12x22 = 264
    EXPECT_EQ(d2.getPhysicalSize(), 200);
    EXPECT_EQ(d2.getMemorySize(), 264);
    EXPECT_EQ(d2.getExtent(0), 10);
    EXPECT_EQ(d2.getExtent(1), 20);

    Domain3D d3(5, 5, 5); // memory 7x7x7 = 343
    EXPECT_EQ(d3.getPhysicalSize(), 125);
    EXPECT_EQ(d3.getMemorySize(), 343);
}

TEST(DomainTest, FlatIndexMapping) {
    Domain2D d(10, 10); // R=1, memory 12x12
    
    // In bounds
    auto idx1 = d.getIndexFlat(Coordinate2D(2, 5));
    ASSERT_TRUE(idx1.has_value());
    EXPECT_EQ(idx1.value(), 3 * 12 + 6);

    auto idx2 = d.getIndexFlat(Coordinate2D(0, 0));
    ASSERT_TRUE(idx2.has_value());
    EXPECT_EQ(idx2.value(), 13); // 1*12 + 1 = 13

    auto idx3 = d.getIndexFlat(Coordinate2D(9, 9));
    ASSERT_TRUE(idx3.has_value());
    EXPECT_EQ(idx3.value(), 10 * 12 + 10); // 130

    // Out of memory bounds (since getIndexFlat allows halo, -1 is allowed but -2 is out of memory for R=1)
    EXPECT_FALSE(d.getIndexFlat(Coordinate2D(-2, 5)).has_value());
    EXPECT_TRUE(d.getIndexFlat(Coordinate2D(10, 5)).has_value()); // mem 11 is valid!
    EXPECT_FALSE(d.getIndexFlat(Coordinate2D(11, 5)).has_value()); // mem 12 is invalid!
    EXPECT_FALSE(d.getIndexFlat(Coordinate2D(5, 11)).has_value());
}

TEST(DomainTest, ToroidalIndexMapping) {
    Domain2D d(10, 10); // R=1, memory 12x12
    
    // In bounds (same as flat)
    EXPECT_EQ(d.getIndex(Coordinate2D(2, 5), BoundaryCondition::Toroidal).value(), d.getIndexFlat(Coordinate2D(2, 5)).value());
    EXPECT_EQ(d.getIndex(Coordinate2D(0, 0), BoundaryCondition::Toroidal).value(), 13);

    // Out of bounds wrapped
    // physical (-1, 5) wrapped to (9, 5) -> mem (10, 6) -> 10*12 + 6 = 126
    EXPECT_EQ(d.getIndex(Coordinate2D(-1, 5), BoundaryCondition::Toroidal).value(), 126); 
    // physical (10, 5) wrapped to (0, 5) -> mem (1, 6) -> 1*12 + 6 = 18
    EXPECT_EQ(d.getIndex(Coordinate2D(10, 5), BoundaryCondition::Toroidal).value(), 18);  
    // physical (2, -1) wrapped to (2, 9) -> mem (3, 10) -> 3*12 + 10 = 46
    EXPECT_EQ(d.getIndex(Coordinate2D(2, -1), BoundaryCondition::Toroidal).value(), 46); 
    // physical (-2, -2) wrapped to (8, 8) -> mem (9, 9) -> 9*12 + 9 = 117
    EXPECT_EQ(d.getIndex(Coordinate2D(-2, -2), BoundaryCondition::Toroidal).value(), 117);
    // physical (11, 11) wrapped to (1, 1) -> mem (2, 2) -> 2*12 + 2 = 26
    EXPECT_EQ(d.getIndex(Coordinate2D(11, 11), BoundaryCondition::Toroidal).value(), 26);
}

TEST(DomainTest, BoundaryConditionEnum) {
    Domain2D d(10, 10);
    Coordinate2D coord(-2, -2); // outside memory

    EXPECT_FALSE(d.getIndex(coord, BoundaryCondition::Flat).has_value());
    EXPECT_EQ(d.getIndex(coord, BoundaryCondition::Toroidal).value(), 117);
}
