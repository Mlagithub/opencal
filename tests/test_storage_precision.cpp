#include <OpenCAL/OpenCAL.hpp>

#include <gtest/gtest.h>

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
