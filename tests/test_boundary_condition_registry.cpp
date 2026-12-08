#include <gtest/gtest.h>

#include <OpenCAL/boundaries/boundary_condition_registry.hpp>

#include <stdexcept>

namespace opencal {
namespace {

using core::RepresentationKind;
using boundaries::BoundaryRegistry;
using boundaries::BoundaryRole;

TEST(BoundaryConditionRegistry, DefaultRegistry) {
    EXPECT_EQ(boundaries::boundary_role(RepresentationKind::Pdf, "Pull",
                                        "BounceBack"),
              BoundaryRole::Wall);
    EXPECT_EQ(boundaries::boundary_role(RepresentationKind::Pdf, "Pull",
                                        "ConvectiveOutflow"),
              BoundaryRole::Outlet);
    EXPECT_FALSE(boundaries::boundary_role(RepresentationKind::Pdf, "Pull",
                                           "ConvectiveOutlet")
                     .has_value());

    EXPECT_EQ(boundaries::boundary_role(RepresentationKind::Moment, "Home",
                                        "VelocityInlet"),
              BoundaryRole::Inlet);
    EXPECT_EQ(boundaries::boundary_role(RepresentationKind::Moment, "Home",
                                        "ConvectiveOutlet"),
              BoundaryRole::Outlet);
    EXPECT_FALSE(boundaries::boundary_role(RepresentationKind::Moment, "Home",
                                           "CurvedWall")
                     .has_value());
}

TEST(BoundaryConditionRegistry, UnknownIsMissing) {
    EXPECT_FALSE(boundaries::boundary_role(RepresentationKind::Pdf, "Pull",
                                           "NoSuchBC")
                     .has_value());
    EXPECT_TRUE(
        boundaries::boundary_names(RepresentationKind::Moment, "Unknown")
            .empty());
}

TEST(BoundaryConditionRegistry, DuplicateIsRejected) {
    BoundaryRegistry registry;
    boundaries::add_boundary(registry, RepresentationKind::Pdf, "Pull", "Wall",
                             BoundaryRole::Wall);
    EXPECT_THROW(boundaries::add_boundary(registry, RepresentationKind::Pdf,
                                          "Pull", "Wall", BoundaryRole::Wall),
                 std::invalid_argument);
}

TEST(BoundaryConditionRegistry, ValidationRejectsWrongPair) {
    EXPECT_NO_THROW(boundaries::validate_boundary_name(
        RepresentationKind::Moment, "Home", "ConvectiveOutlet"));
    EXPECT_THROW(boundaries::validate_boundary_name(
                     RepresentationKind::Pdf, "Pull", "ConvectiveOutlet"),
                 std::invalid_argument);
}

} // namespace
} // namespace opencal
