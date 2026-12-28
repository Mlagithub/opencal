#include <OpenCAL/boundaries/moment/boundaries.hpp>
#include <OpenCAL/boundaries/moment/moment_inlet_outlet.hpp>
#include <OpenCAL/boundaries/moment/moment_periodic_symmetry.hpp>
#include <OpenCAL/boundaries/moment/moment_wall.hpp>

#include <gtest/gtest.h>

namespace opencal
{
    namespace
    {

        using Registry =
            boundaries::moment::BoundaryRegistry<2, opencal::core::real_t, opencal::core::real_t>;
        using opencal::BoundaryKind;

        TEST(MomentBoundaryGroups, WallGroup)
        {
            Registry registry;
            boundaries::moment::register_wall_conditions(registry);
            EXPECT_TRUE(registry.contains(BoundaryKind::BounceBack));
            EXPECT_TRUE(registry.contains(BoundaryKind::MovingWall));
            EXPECT_FALSE(registry.contains(BoundaryKind::VelocityInlet));
        }

        TEST(MomentBoundaryGroups, InletOutletGroup)
        {
            Registry registry;
            boundaries::moment::register_inlet_outlet_conditions(registry);
            EXPECT_TRUE(registry.contains(BoundaryKind::VelocityInlet));
            EXPECT_TRUE(registry.contains(BoundaryKind::ZeroGradientOutlet));
            EXPECT_TRUE(registry.contains(BoundaryKind::ConvectiveOutlet));
            EXPECT_TRUE(registry.contains(BoundaryKind::PressureOutlet));
            EXPECT_FALSE(registry.contains(BoundaryKind::BounceBack));
        }

        TEST(MomentBoundaryGroups, PeriodicSymmetryGroup)
        {
            Registry registry;
            boundaries::moment::register_periodic_symmetry_conditions(registry);
            EXPECT_TRUE(registry.contains(BoundaryKind::Periodic));
            EXPECT_TRUE(registry.contains(BoundaryKind::Symmetry));
            EXPECT_FALSE(registry.contains(BoundaryKind::ConvectiveOutlet));
        }

        TEST(MomentBoundaryGroups, BuiltinsCoverAllGroups)
        {
            Registry registry;
            boundaries::moment::register_builtin_boundaries(registry);
            EXPECT_TRUE(registry.contains(BoundaryKind::BounceBack));
            EXPECT_TRUE(registry.contains(BoundaryKind::MovingWall));
            EXPECT_TRUE(registry.contains(BoundaryKind::VelocityInlet));
            EXPECT_TRUE(registry.contains(BoundaryKind::ZeroGradientOutlet));
            EXPECT_TRUE(registry.contains(BoundaryKind::ConvectiveOutlet));
            EXPECT_TRUE(registry.contains(BoundaryKind::PressureOutlet));
            EXPECT_TRUE(registry.contains(BoundaryKind::Periodic));
            EXPECT_TRUE(registry.contains(BoundaryKind::Symmetry));
        }

    } // namespace
} // namespace opencal
