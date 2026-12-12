#include <gtest/gtest.h>
#include <OpenCAL/domain/force_accumulator.hpp>

#include <array>

using opencal::domain::ForceAccumulator;
using opencal::domain::ForceReference;

namespace
{
    using Acc2 = ForceAccumulator<2>;
    using force_t = Acc2::force_t;
    using moment_t = Acc2::moment_t;
} // namespace

TEST(ForceAccumulator, ZonesPartitionTheGlobalSum)
{
    Acc2 acc;
    acc.add_zone(0, force_t{1.0, -2.0}, force_t{0.5, -1.0},
                 force_t{0.5, -1.0}, moment_t{0.0, 0.0, 3.0});
    acc.add_zone(1, force_t{4.0, 6.0}, force_t{1.5, 2.0},
                 force_t{2.5, 4.0}, moment_t{0.0, 0.0, -1.0});

    EXPECT_EQ(acc.total(), (force_t{5.0, 4.0}));
    EXPECT_EQ(acc.pressure(), (force_t{2.0, 1.0}));
    EXPECT_EQ(acc.viscous(), (force_t{3.0, 3.0}));
    EXPECT_EQ(acc.moment(), (moment_t{0.0, 0.0, 2.0}));

    for (int z = 0; z < 2; ++z)
        for (int d = 0; d < 2; ++d)
            EXPECT_DOUBLE_EQ(acc.zone_total(z)[d],
                             acc.zone_pressure(z)[d] + acc.zone_viscous(z)[d]);
}

TEST(ForceAccumulator, CoefficientsUseDynamicPressure)
{
    ForceReference<2> ref;
    ref.rho = 1.0;
    ref.u = 2.0;
    ref.length = 4.0;

    Acc2 acc(ref);
    // Dynamic area = 0.5 * rho * u^2 * L = 0.5 * 1 * 4 * 4 = 8.
    acc.add_total(force_t{16.0, 8.0}, force_t{0.0, 0.0}, force_t{0.0, 0.0});

    const auto coeff = acc.coefficients();
    EXPECT_DOUBLE_EQ(coeff.cd, 2.0);
    EXPECT_DOUBLE_EQ(coeff.cl, 1.0);
}

TEST(ForceAccumulator, MomentIsShiftedToTheReferenceCentre)
{
    ForceReference<2> ref;
    ref.rho = 1.0;
    ref.u = 2.0;
    ref.length = 4.0;
    ref.center = {1.0, 1.0, 0.0};

    Acc2 acc(ref);
    // Raw moment about the lattice origin plus a force at that centre.
    acc.add_total(force_t{0.0, 2.0}, force_t{0.0, 0.0}, force_t{0.0, 0.0},
                  moment_t{0.0, 0.0, 5.0});

    // centre x F = (0, 0, 1*2 - 1*0) = (0, 0, 2), so the shifted moment is 3.
    EXPECT_DOUBLE_EQ(acc.moment_about_center()[2], 3.0);
    EXPECT_DOUBLE_EQ(acc.coefficients().cm, 3.0 / (8.0 * 4.0));
}

TEST(ForceAccumulator, AllreduceHookSumsEveryValue)
{
    Acc2 acc;
    acc.resize_zones(2);
    acc.add_zone(0, force_t{1.0, 0.0}, force_t{0.0, 0.0}, force_t{0.0, 0.0});
    acc.add_zone(1, force_t{0.0, 2.0}, force_t{0.0, 0.0}, force_t{0.0, 0.0});

    int calls = 0;
    acc.set_allreduce([&](opencal::core::real_t *data, int n) {
        ++calls;
        for (int i = 0; i < n; ++i)
            data[i] += opencal::core::real_t(10); // pretend every value arrives from one more rank
    });
    acc.reduce();

    // One call for each of total, pressure, viscous, moment and for each
    // zone's four arrays.
    EXPECT_EQ(calls, 4 + 2 * 4);
    EXPECT_EQ(acc.total(), (force_t{11.0, 12.0}));
    EXPECT_EQ(acc.zone_total(0), (force_t{11.0, 10.0}));
    EXPECT_EQ(acc.zone_total(1), (force_t{10.0, 12.0}));
}

TEST(ForceAccumulator, ResetClearsEverything)
{
    Acc2 acc;
    acc.add_zone(0, force_t{3.0, 4.0}, force_t{1.0, 2.0}, force_t{2.0, 2.0},
                 moment_t{1.0, 2.0, 3.0});
    acc.reset();

    EXPECT_EQ(acc.total(), (force_t{0.0, 0.0}));
    EXPECT_EQ(acc.pressure(), (force_t{0.0, 0.0}));
    EXPECT_EQ(acc.viscous(), (force_t{0.0, 0.0}));
    EXPECT_EQ(acc.moment(), (moment_t{0.0, 0.0, 0.0}));
    EXPECT_EQ(acc.zone_total(0), (force_t{0.0, 0.0}));
    EXPECT_EQ(acc.zone_moment(0), (moment_t{0.0, 0.0, 0.0}));
}
