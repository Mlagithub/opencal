#include <OpenCAL/domain/force_accumulator.hpp>

#include <gtest/gtest.h>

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
    acc.add_zone(0, force_t{1.0, -2.0}, force_t{0.5, -1.0}, force_t{0.5, -1.0},
                 moment_t{0.0, 0.0, 3.0});
    acc.add_zone(1, force_t{4.0, 6.0}, force_t{1.5, 2.0}, force_t{2.5, 4.0},
                 moment_t{0.0, 0.0, -1.0});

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
    acc.add_total(force_t{0.0, 2.0}, force_t{0.0, 0.0}, force_t{0.0, 0.0}, moment_t{0.0, 0.0, 5.0});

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
    acc.set_allreduce(
        [&](opencal::core::real_t *data, int n)
        {
            ++calls;
            for (int i = 0; i < n; ++i)
                data[i] +=
                    opencal::core::real_t(10); // pretend every value arrives from one more rank
        });
    acc.reduce();

    // One call for each of total, pressure, viscous, moment and for each
    // zone's four arrays.
    EXPECT_EQ(calls, 4 + 2 * 4);
    EXPECT_EQ(acc.total(), (force_t{11.0, 12.0}));
    EXPECT_EQ(acc.zone_total(0), (force_t{11.0, 10.0}));
    EXPECT_EQ(acc.zone_total(1), (force_t{10.0, 12.0}));
}

TEST(ForceAccumulator, PackedReduceSumsEverySlotInOneBuffer)
{
    Acc2 acc;
    acc.resize_zones(2);
    acc.add_zone(0, force_t{1.0, 2.0}, force_t{3.0, 4.0}, force_t{5.0, 6.0},
                 moment_t{7.0, 8.0, 9.0});
    acc.add_zone(1, force_t{10.0, 20.0}, force_t{30.0, 40.0}, force_t{50.0, 60.0},
                 moment_t{70.0, 80.0, 90.0});

    const std::vector<opencal::core::real_t> expected{
        11.0, 22.0, 33.0, 44.0, 55.0, 66.0, 77.0, 88.0, 99.0, 1.0,  2.0,  3.0,  4.0, 5.0,
        6.0,  7.0,  8.0,  9.0,  10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0};

    int calls = 0;
    std::vector<opencal::core::real_t> seen;
    acc.reduce_packed(
        [&](opencal::core::real_t *data, std::size_t count)
        {
            ++calls;
            seen.assign(data, data + count);
            const opencal::core::real_t addend = opencal::core::real_t(100);
            for (std::size_t i = 0; i < count; ++i)
                data[i] += addend;
        });

    EXPECT_EQ(calls, 1);
    ASSERT_EQ(seen.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
        EXPECT_EQ(seen[i], expected[i]) << "slot " << i;

    EXPECT_EQ(acc.total(), (force_t{111.0, 122.0}));
    EXPECT_EQ(acc.pressure(), (force_t{133.0, 144.0}));
    EXPECT_EQ(acc.viscous(), (force_t{155.0, 166.0}));
    EXPECT_EQ(acc.moment(), (moment_t{177.0, 188.0, 199.0}));
    EXPECT_EQ(acc.zone_total(0), (force_t{101.0, 102.0}));
    EXPECT_EQ(acc.zone_pressure(0), (force_t{103.0, 104.0}));
    EXPECT_EQ(acc.zone_viscous(0), (force_t{105.0, 106.0}));
    EXPECT_EQ(acc.zone_moment(0), (moment_t{107.0, 108.0, 109.0}));
    EXPECT_EQ(acc.zone_total(1), (force_t{110.0, 120.0}));
    EXPECT_EQ(acc.zone_pressure(1), (force_t{130.0, 140.0}));
    EXPECT_EQ(acc.zone_viscous(1), (force_t{150.0, 160.0}));
    EXPECT_EQ(acc.zone_moment(1), (moment_t{170.0, 180.0, 190.0}));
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
