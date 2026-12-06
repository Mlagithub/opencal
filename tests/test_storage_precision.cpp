#include <gtest/gtest.h>
#include <OpenCAL/OpenCAL.hpp>
#include <cmath>
#include <cstdint>
#include <type_traits>

using namespace opencal;

// =============================================================================
// compute_t / storage_t separation
// =============================================================================

TEST(StoragePrecision, ComputeAlias)
{
    static_assert(std::is_same_v<core::real_t, core::compute_t>,
                  "real_t must remain the compute type");
    SUCCEED();
}

TEST(StoragePrecision, CodecTraits)
{
    static_assert(!domain::ValueCodec<double>::quantized);
    static_assert(!domain::ValueCodec<float>::quantized);
    static_assert(domain::ValueCodec<std::int16_t>::quantized);
    SUCCEED();
}

// =============================================================================
// BasicFieldStorage
// =============================================================================

TEST(StoragePrecision, DefaultLayoutStride)
{
    domain::FieldStorage s(10, 3, 1.5);
    EXPECT_EQ(s.num_nodes(), 10u);
    EXPECT_EQ(s.padded_nodes(), 10u); // align == 1 keeps stride == num_nodes
    EXPECT_EQ(s.num_components(), 3u);
    EXPECT_EQ(static_cast<core::Index>(s.component(1) - s.data()), 10u);
    EXPECT_DOUBLE_EQ(s.component(1)[0], 1.5);
}

TEST(StoragePrecision, AlignedPadding)
{
    domain::FieldStorage s(10, 2, 0.0, /*align=*/8);
    EXPECT_EQ(s.padded_nodes(), 16u);
    EXPECT_EQ(static_cast<core::Index>(s.component(1) - s.data()), 16u);
    // padded tail is allocated and addressable
    s.component(1)[15] = 2.0;
    EXPECT_DOUBLE_EQ(s.component(1)[15], 2.0);
}

TEST(StoragePrecision, FloatStorageRoundTrip)
{
    auto st = domain::make_field_storage<float>(5, 4, 4);
    static_assert(std::is_same_v<decltype(st->data()), float *>);

    domain::MacroStorageView<float> m(*st);
    m.set_rho(0, 1.25);
    m.set_ux(1, -0.5);
    m.set_uy(2, 3.0);
    m.set_uz(3, 0.125);

    EXPECT_NEAR(m.rho(0), 1.25, 1e-6);
    EXPECT_NEAR(m.ux(1), -0.5, 1e-6);
    EXPECT_NEAR(m.uy(2), 3.0, 1e-6);
    EXPECT_NEAR(m.uz(3), 0.125, 1e-6);
}

TEST(StoragePrecision, ScalarViewRoundTrip)
{
    auto st = domain::make_field_storage<float>(4, 1);
    domain::ScalarStorageView<float> s(*st);
    s.set_value(2, 0.375);
    EXPECT_NEAR(s.value(2), 0.375, 1e-6);
}

TEST(StoragePrecision, PdfViewLayoutAndRoundTrip)
{
    using L = core::lattice::D2Q9;
    auto st = domain::make_field_storage<float>(7, 2 * L::Q, /*align=*/4);
    domain::PdfStorageView<L, float> pdf(*st, 7, 1, 1);

    pdf.set_f(3, 5, 1, 0.75);
    EXPECT_NEAR(pdf.f(3, 5, 1), 0.75, 1e-6);

    const core::Index expected =
        static_cast<core::Index>(1) * (L::Q * st->padded_nodes()) +
        static_cast<core::Index>(5) * st->padded_nodes() + 3;
    EXPECT_NEAR(st->data()[expected], 0.75, 1e-6);

    // parity 0 slot is independent
    EXPECT_NEAR(pdf.f(3, 5, 0), 0.0, 1e-12);
}

// =============================================================================
// int16 fixed-point codec
// =============================================================================

TEST(StoragePrecision, Int16RoundTripWithinHalfLsb)
{
    const float scale = 0.001f;
    auto p = domain::ValueCodec<std::int16_t>::make_params(scale, -0.5f);

    const double values[] = {-1.0, -0.37, -0.001, 0.0, 0.25, 0.9};
    for (double v : values)
    {
        const auto raw = domain::ValueCodec<std::int16_t>::store(v, p);
        const double back = domain::ValueCodec<std::int16_t>::load(raw, p);
        EXPECT_LE(std::abs(back - v), 0.5 * scale + 1e-12) << "v=" << v;
    }
}

TEST(StoragePrecision, Int16Saturates)
{
    auto p = domain::ValueCodec<std::int16_t>::make_params(1.0f, 0.0f);
    EXPECT_EQ(domain::ValueCodec<std::int16_t>::store(1e9, p), 32767);
    EXPECT_EQ(domain::ValueCodec<std::int16_t>::store(-1e9, p), -32768);
}

TEST(StoragePrecision, Int16FieldStorageRoundTrip)
{
    auto st = domain::make_field_storage<std::int16_t>(4, 1);
    auto p = domain::ValueCodec<std::int16_t>::make_params(0.01f, 0.0f);
    domain::ScalarStorageView<std::int16_t> s(*st, p);

    s.set_value(1, 0.25);
    EXPECT_NEAR(s.value(1), 0.25, 0.5 * 0.01 + 1e-9);
}
