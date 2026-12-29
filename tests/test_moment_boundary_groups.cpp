#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/boundary_kind.hpp>

#include <gtest/gtest.h>

namespace opencal
{
    namespace
    {

        using opencal::BoundaryKind;
        using opencal::boundaries::boundary_constraint_descriptor;
        using opencal::boundaries::boundary_constraint_kind;
        using opencal::boundaries::BoundaryConstraintKind;

        TEST(MomentBoundaryGroups, WallGroup)
        {
            EXPECT_EQ(boundary_constraint_kind(BoundaryKind::BounceBack),
                      BoundaryConstraintKind::NoSlip);
            EXPECT_EQ(boundary_constraint_kind(BoundaryKind::MovingWall),
                      BoundaryConstraintKind::MovingNoSlip);
            EXPECT_EQ(boundary_constraint_kind(BoundaryKind::CurvedWall),
                      BoundaryConstraintKind::NoSlip);
            EXPECT_FALSE(
                boundary_constraint_descriptor(BoundaryConstraintKind::NoSlip).reads_velocity);
            EXPECT_TRUE(boundary_constraint_descriptor(BoundaryConstraintKind::MovingNoSlip)
                            .reads_velocity);
        }

        TEST(MomentBoundaryGroups, InletOutletGroup)
        {
            EXPECT_EQ(boundary_constraint_kind(BoundaryKind::VelocityInlet),
                      BoundaryConstraintKind::PrescribedVelocity);
            EXPECT_EQ(boundary_constraint_kind(BoundaryKind::NeeVelocityInlet),
                      BoundaryConstraintKind::PrescribedVelocity);
            EXPECT_EQ(boundary_constraint_kind(BoundaryKind::ZeroGradientOutlet),
                      BoundaryConstraintKind::ZeroGradient);
            EXPECT_EQ(boundary_constraint_kind(BoundaryKind::ConvectiveOutlet),
                      BoundaryConstraintKind::Convective);
            EXPECT_EQ(boundary_constraint_kind(BoundaryKind::PressureOutlet),
                      BoundaryConstraintKind::PrescribedPressure);
            EXPECT_TRUE(
                boundary_constraint_descriptor(BoundaryConstraintKind::ZeroGradient).reads_donor);
            EXPECT_TRUE(boundary_constraint_descriptor(BoundaryConstraintKind::PrescribedPressure)
                            .reads_donor);
        }

        TEST(MomentBoundaryGroups, PeriodicSymmetryGroup)
        {
            EXPECT_EQ(boundary_constraint_kind(BoundaryKind::Periodic),
                      BoundaryConstraintKind::Periodic);
            EXPECT_EQ(boundary_constraint_kind(BoundaryKind::Symmetry),
                      BoundaryConstraintKind::Symmetry);
            EXPECT_TRUE(
                boundary_constraint_descriptor(BoundaryConstraintKind::Symmetry).reads_donor);
            EXPECT_FALSE(
                boundary_constraint_descriptor(BoundaryConstraintKind::Periodic).reads_donor);
        }

        TEST(MomentBoundaryGroups, BuiltinsCoverAllGroups)
        {
            const BoundaryKind kinds[] = {
                BoundaryKind::VelocityInlet,      BoundaryKind::NeeVelocityInlet,
                BoundaryKind::ZeroGradientOutlet, BoundaryKind::ConvectiveOutlet,
                BoundaryKind::PressureOutlet,     BoundaryKind::Symmetry,
                BoundaryKind::Periodic,           BoundaryKind::BounceBack,
                BoundaryKind::MovingWall,         BoundaryKind::CurvedWall,
            };
            for (BoundaryKind kind : kinds)
            {
                const BoundaryConstraintKind constraint_kind = boundary_constraint_kind(kind);
                EXPECT_EQ(boundary_constraint_descriptor(constraint_kind).kind, constraint_kind);
                EXPECT_STRNE(boundaries::boundary_kind_name(kind), "Unknown");
            }
        }

    } // namespace
} // namespace opencal
