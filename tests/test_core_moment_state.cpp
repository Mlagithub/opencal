#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>

namespace
{
    /// Round-off budget of the build's compute precision.  The values on this
    /// path travel through core::real_t, so an exact comparison only holds in
    /// a double-precision build.
    constexpr double kRealTol = std::is_same_v<opencal::core::real_t, float> ? 1e-6 : 1e-12;

    template <class A, class B> void expect_close(A a, B b)
    {
        EXPECT_NEAR(a, b, kRealTol);
    }
} // namespace

namespace core = opencal::core;
using core::Index;

TEST(CoreMomentLayout, ComponentCounts)
{
    static_assert(opencal::representation::moment::MomentLayout<2>::n_macro == 3);
    static_assert(opencal::representation::moment::MomentLayout<2>::n_pi == 3);
    static_assert(opencal::representation::moment::MomentLayout<3>::n_macro == 4);
    static_assert(opencal::representation::moment::MomentLayout<3>::n_pi == 6);
    SUCCEED();
}

TEST(CoreMomentLayout, PerNodeStorageValues)
{
    // Two layers, one macro block and one symmetric Pi block per node.
    static_assert(2 * (opencal::representation::moment::MomentLayout<2>::n_macro +
                       opencal::representation::moment::MomentLayout<2>::n_pi) ==
                  12);
    static_assert(2 * (opencal::representation::moment::MomentLayout<3>::n_macro +
                       opencal::representation::moment::MomentLayout<3>::n_pi) ==
                  20);
    SUCCEED();
}

TEST(CoreMomentLayout, PiIndexIsSymmetricAndContiguous)
{
    // D=2: xx, xy, yy
    static_assert(opencal::representation::moment::MomentLayout<2>::pi_index(0, 0) == 0);
    static_assert(opencal::representation::moment::MomentLayout<2>::pi_index(0, 1) == 1);
    static_assert(opencal::representation::moment::MomentLayout<2>::pi_index(1, 0) == 1);
    static_assert(opencal::representation::moment::MomentLayout<2>::pi_index(1, 1) == 2);

    // D=3: xx, xy, xz, yy, yz, zz
    static_assert(opencal::representation::moment::MomentLayout<3>::pi_index(0, 0) == 0);
    static_assert(opencal::representation::moment::MomentLayout<3>::pi_index(0, 1) == 1);
    static_assert(opencal::representation::moment::MomentLayout<3>::pi_index(0, 2) == 2);
    static_assert(opencal::representation::moment::MomentLayout<3>::pi_index(1, 0) == 1);
    static_assert(opencal::representation::moment::MomentLayout<3>::pi_index(1, 1) == 3);
    static_assert(opencal::representation::moment::MomentLayout<3>::pi_index(1, 2) == 4);
    static_assert(opencal::representation::moment::MomentLayout<3>::pi_index(2, 0) == 2);
    static_assert(opencal::representation::moment::MomentLayout<3>::pi_index(2, 1) == 4);
    static_assert(opencal::representation::moment::MomentLayout<3>::pi_index(2, 2) == 5);
}

TEST(CoreMomentStorage, LayersAreIndependent)
{
    opencal::representation::moment::MomentStorage<2, opencal::core::real_t, opencal::core::real_t>
        s(8);
    opencal::representation::moment::MomentView<2, opencal::core::real_t, opencal::core::real_t>
        cur(s.current());
    opencal::representation::moment::MomentView<2, opencal::core::real_t, opencal::core::real_t>
        nxt(s.next());

    EXPECT_NE(static_cast<const void *>(s.current().macro.data()),
              static_cast<const void *>(s.next().macro.data()));

    cur.set_rho(0, 1.0);
    nxt.set_rho(0, 2.0);
    expect_close(cur.rho(0), 1.0);
    expect_close(nxt.rho(0), 2.0);

    s.swap();
    opencal::representation::moment::MomentView<2, opencal::core::real_t, opencal::core::real_t>
        new_cur(s.current());
    expect_close(new_cur.rho(0), 2.0);
}

TEST(CoreMomentStorage, ThreeDimensionalPairAccess)
{
    opencal::representation::moment::MomentStorage<3, opencal::core::real_t, opencal::core::real_t>
        s(5);
    opencal::representation::moment::MomentView<3, opencal::core::real_t, opencal::core::real_t> v(
        s.current());

    v.set_u(2, 2, 0.3);
    v.set_pi(2, 2, 2, -0.7); // zz
    v.set_pi(2, 0, 2, 0.25); // xz
    expect_close(v.u(2, 2), 0.3);
    expect_close(v.pi(2, 2, 2), -0.7);
    expect_close(v.pi(2, 2, 0), 0.25);
    expect_close(v.pi(2, 0), 0.0);
    expect_close(v.pi(2, 3), 0.0); // yy untouched
}

TEST(CoreMomentStorage, QuantizedPi)
{
    opencal::representation::moment::MomentStorage<2, float, std::int16_t> s(4, /*align=*/4);
    s.set_pi_params(opencal::domain::ValueCodec<std::int16_t>::make_params(0.001f, 0.0f));
    opencal::representation::moment::MomentView<2, float, std::int16_t> v(
        s.current(), s.macro_params(), s.pi_params());

    v.set_rho(1, 1.25f);
    v.set_u(1, 0, -0.5f);
    v.set_u(1, 1, 0.75f);
    v.set_pi(1, 0, 0, 0.012f);
    v.set_pi(1, 0, 1, -0.004f);
    v.set_pi(1, 1, 1, -0.008f);

    EXPECT_NEAR(v.rho(1), 1.25f, 1e-6f);
    EXPECT_NEAR(v.u(1, 0), -0.5f, 1e-6f);
    EXPECT_NEAR(v.u(1, 1), 0.75f, 1e-6f);
    EXPECT_NEAR(v.pi(1, 0, 0), 0.012f, 0.0005f);
    EXPECT_NEAR(v.pi(1, 0, 1), -0.004f, 0.0005f);
    EXPECT_NEAR(v.pi(1, 1, 1), -0.008f, 0.0005f);

    // Raw fixed-point value of Pi[xx][1]: 0.012 / 0.001 = 12.
    const Index stride = s.current().pi.padded_nodes();
    EXPECT_EQ(s.current().pi.data()[0 * stride + 1], static_cast<std::int16_t>(12));
}

TEST(CoreMomentStorage, AlignedStride)
{
    opencal::representation::moment::MomentStorage<2, opencal::core::real_t, opencal::core::real_t>
        s(10, /*align=*/8);
    EXPECT_EQ(s.current().macro.padded_nodes(), 16u);
    EXPECT_EQ(s.current().pi.padded_nodes(), 16u);
    EXPECT_EQ(s.current().macro.num_components(), 3u);
    EXPECT_EQ(s.current().pi.num_components(), 3u);
}
