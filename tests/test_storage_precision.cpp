#include <OpenCAL/OpenCAL.hpp>
#include <OpenCAL/core/simd.hpp>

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
    EXPECT_EQ(s.padded_nodes(), 32u); // default align == 32 for SIMD/Warp alignment
    EXPECT_EQ(s.num_components(), 3u);
    EXPECT_EQ(static_cast<core::Index>(s.component(1) - s.data()), 32u);
    EXPECT_DOUBLE_EQ(s.component(1)[0], 1.5);

    domain::FieldStorage unpadded(10, 3, 1.5, /*align=*/1);
    EXPECT_EQ(unpadded.padded_nodes(), 10u);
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

TEST(StoragePrecision, FieldStorageBasePointerAndComponentsAre64ByteAligned)
{
    constexpr std::size_t double_align = 64u / sizeof(double);
    domain::BasicFieldStorage<double> doubles(13, 4, 0.0, double_align);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(doubles.data()) % 64u, 0u);
    for (core::Index component_index = 0; component_index < doubles.num_components();
         ++component_index)
    {
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(doubles.component(component_index)) % 64u, 0u);
    }

    constexpr std::size_t float_align = 64u / sizeof(float);
    domain::BasicFieldStorage<float> floats(17, 3, 0.0f, float_align);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(floats.data()) % 64u, 0u);
    for (core::Index component_index = 0; component_index < floats.num_components();
         ++component_index)
    {
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(floats.component(component_index)) % 64u, 0u);
    }
}

TEST(StoragePrecision, RuntimeSimdDetectionIsConsistent)
{
    const bool avx2 = core::has_avx2();
    EXPECT_EQ(core::active_simd_isa(), avx2 ? core::SimdIsa::Avx2 : core::SimdIsa::Scalar);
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
