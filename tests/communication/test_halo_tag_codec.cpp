// ============================================================================
//  test_halo_tag_codec.cpp — symmetric halo tag assignment and envelope checks
// ============================================================================

#include <OpenCAL/communication/halo_tag_codec.hpp>
#include <OpenCAL/domain/block.hpp>

#undef ASSERT_EQ
#undef ASSERT_NE
#undef ASSERT_LT
#undef ASSERT_LE
#undef ASSERT_GT
#undef ASSERT_GE
#undef ASSERT_NEAR

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{

    using opencal::LatticeTag;
    using opencal::communication::HaloAxisMask;
    using opencal::communication::HaloMessageHeader;
    using opencal::communication::HaloTagCodec;
    using opencal::communication::HaloTagKey;
    using opencal::core::Index;
    using opencal::core::LatticeIndex;
    using opencal::domain::BlockDomain;
    using opencal::domain::BlockId;

    constexpr Index kOtherHighBlockId = 10002;
    constexpr std::uint32_t kInvalidPayloadWords = 127;

    int find_direction(LatticeTag tag, int offset_x, int offset_y, int offset_z)
    {
        for (int q = 0; q < opencal::lattice_q(tag); ++q)
        {
            const LatticeIndex offset = opencal::lattice_offset(tag, q);
            if (offset.x == offset_x && offset.y == offset_y && offset.z == offset_z)
                return q;
        }
        return -1;
    }

    LatticeIndex active_flow(LatticeTag tag, int direction, const BlockDomain &block)
    {
        LatticeIndex flow = opencal::lattice_offset(tag, direction);
        if (block.halo_x() <= 0)
            flow.x = 0;
        if (block.halo_y() <= 0)
            flow.y = 0;
        if (block.halo_z() <= 0)
            flow.z = 0;
        return flow;
    }

    BlockId block_id_of(Index value)
    {
        return BlockId::from_index(value);
    }

    std::vector<HaloTagKey> sample_keys()
    {
        const BlockDomain low(5000, 8, 8, 4, 1, 1, 0);
        const BlockDomain high(10001, 8, 8, 4, 1, 1, 0);
        const BlockDomain other_high(kOtherHighBlockId, 8, 8, 4, 1, 1, 0);
        const int positive_x = find_direction(LatticeTag::D2Q9, 1, 0, 0);
        const int diagonal = find_direction(LatticeTag::D2Q9, 1, 1, 0);
        EXPECT_GE(positive_x, 0);
        EXPECT_GE(diagonal, 0);

        std::vector<HaloTagKey> keys;
        keys.push_back(HaloTagCodec::make_key(
            block_id_of(low.block_id()), block_id_of(high.block_id()),
            active_flow(LatticeTag::D2Q9, positive_x, low), HaloAxisMask::ActiveOnly));
        keys.push_back(HaloTagCodec::make_key(
            block_id_of(low.block_id()), block_id_of(other_high.block_id()),
            active_flow(LatticeTag::D2Q9, positive_x, low), HaloAxisMask::ActiveOnly));
        keys.push_back(HaloTagCodec::make_key(
            block_id_of(low.block_id()), block_id_of(high.block_id()),
            active_flow(LatticeTag::D2Q9, diagonal, low), HaloAxisMask::ActiveOnly));
        return keys;
    }

    TEST(HaloTagCodec, MirroredDirectionsProduceEqualKeysWithLargeBlockIds)
    {
        const BlockDomain low(5000, 8, 8, 4, 1, 0, 0);
        const BlockDomain high(10001, 8, 8, 4, 1, 0, 0);
        const int positive_x = find_direction(LatticeTag::D2Q9, 1, 0, 0);
        const int negative_x = find_direction(LatticeTag::D2Q9, -1, 0, 0);
        ASSERT_GE(positive_x, 0);
        ASSERT_GE(negative_x, 0);

        const HaloTagKey from_low = HaloTagCodec::make_key(
            block_id_of(low.block_id()), block_id_of(high.block_id()),
            active_flow(LatticeTag::D2Q9, positive_x, low), HaloAxisMask::ActiveOnly);
        const HaloTagKey from_high = HaloTagCodec::make_key(
            block_id_of(high.block_id()), block_id_of(low.block_id()),
            active_flow(LatticeTag::D2Q9, negative_x, high), HaloAxisMask::ActiveOnly);

        EXPECT_TRUE(from_low == from_high);
        EXPECT_EQ(from_low.low_block, 5000u);
        EXPECT_EQ(from_low.high_block, 10001u);
        EXPECT_NE(from_low.face_bits, 0u);
    }

    TEST(HaloTagCodec, AxisMaskDropsInactiveFlowComponents)
    {
        const BlockDomain block(7, 8, 8, 4, 1, 0, 0);
        const int positive_x = find_direction(LatticeTag::D2Q9, 1, 0, 0);
        const int positive_y = find_direction(LatticeTag::D2Q9, 0, 1, 0);
        const int diagonal = find_direction(LatticeTag::D2Q9, 1, 1, 0);
        ASSERT_GE(positive_x, 0);
        ASSERT_GE(positive_y, 0);
        ASSERT_GE(diagonal, 0);

        const LatticeIndex positive_y_flow = opencal::lattice_offset(LatticeTag::D2Q9, positive_y);
        const HaloTagKey plain = HaloTagCodec::make_key(
            block_id_of(block.block_id()), block_id_of(8), positive_y_flow, HaloAxisMask::All);
        // 块只在 x 轴带 halo：调用方按块活跃轴过滤后纯 y 位移全零，make_key 拒绝全零位移。
        EXPECT_THROW(HaloTagCodec::make_key(block_id_of(block.block_id()), block_id_of(8),
                                            active_flow(LatticeTag::D2Q9, positive_y, block),
                                            HaloAxisMask::ActiveOnly),
                     ::InvalidArgument);
        const HaloTagKey reference = HaloTagCodec::make_key(
            block_id_of(block.block_id()), block_id_of(8),
            active_flow(LatticeTag::D2Q9, positive_x, block), HaloAxisMask::ActiveOnly);
        const HaloTagKey masked_diagonal = HaloTagCodec::make_key(
            block_id_of(block.block_id()), block_id_of(8),
            active_flow(LatticeTag::D2Q9, diagonal, block), HaloAxisMask::ActiveOnly);

        EXPECT_NE(plain.face_bits, 0u);
        EXPECT_TRUE(masked_diagonal == reference);
    }

    TEST(HaloTagCodec, RejectsInvalidFlowOffsetsAndAcceptsFaceDirectionOverload)
    {
        EXPECT_THROW(HaloTagCodec::make_key(block_id_of(0), block_id_of(1), LatticeIndex{0, 0, 0},
                                            HaloAxisMask::All),
                     ::InvalidArgument);
        EXPECT_THROW(HaloTagCodec::make_key(block_id_of(0), block_id_of(1), LatticeIndex{2, 0, 0},
                                            HaloAxisMask::All),
                     ::InvalidArgument);
        EXPECT_THROW(HaloTagCodec::make_key(block_id_of(0), block_id_of(1), LatticeIndex{0, -2, 0},
                                            HaloAxisMask::All),
                     ::InvalidArgument);
        const HaloTagKey from_direction = HaloTagCodec::make_key(
            block_id_of(0), block_id_of(1), opencal::core::FaceDirection::XPos, HaloAxisMask::All);
        const HaloTagKey from_offset = HaloTagCodec::make_key(
            block_id_of(0), block_id_of(1), LatticeIndex{1, 0, 0}, HaloAxisMask::All);
        EXPECT_TRUE(from_direction == from_offset);
    }

    TEST(HaloTagCodec, AssignTagsIsOrderIndependentAndBounded)
    {
        const auto keys = sample_keys();
        const auto tags = HaloTagCodec::assign_tags(keys, 32767);
        ASSERT_EQ(tags.size(), keys.size());
        for (const int tag : tags)
        {
            EXPECT_GE(tag, 1);
            EXPECT_LE(tag, 32767);
        }

        std::vector<HaloTagKey> reversed(keys.rbegin(), keys.rend());
        const auto reversed_tags = HaloTagCodec::assign_tags(reversed, 32767);
        for (std::size_t i = 0; i < keys.size(); ++i)
        {
            const auto it = std::find(reversed.begin(), reversed.end(), keys[i]);
            ASSERT_NE(it, reversed.end());
            const std::size_t reversed_index = static_cast<std::size_t>(it - reversed.begin());
            EXPECT_EQ(tags[i], reversed_tags[reversed_index]);
        }
    }

    TEST(HaloTagCodec, AssignTagsHonoursTransportBound)
    {
        const auto keys = sample_keys();
        ASSERT_GE(keys.size(), 2u);
        const auto tags = HaloTagCodec::assign_tags(std::vector<HaloTagKey>{keys[0], keys[1]}, 2);
        ASSERT_EQ(tags.size(), 2u);
        EXPECT_NE(tags[0], tags[1]);
        EXPECT_LE(tags[0], 2);
        EXPECT_LE(tags[1], 2);
        EXPECT_THROW(HaloTagCodec::assign_tags(keys, static_cast<int>(keys.size()) - 1),
                     ::opencal::ConfigValidationFailed);
        EXPECT_THROW(HaloTagCodec::assign_tags(keys, 0), ::opencal::ConfigValidationFailed);
    }

    TEST(HaloTagCodec, AssignTagsRejectsDuplicateKeys)
    {
        const auto keys = sample_keys();
        ASSERT_GE(keys.size(), 2u);
        const std::vector<HaloTagKey> duplicate{keys[0], keys[0]};
        EXPECT_THROW(HaloTagCodec::assign_tags(duplicate, 32767),
                     ::opencal::ConfigValidationFailed);
    }

    TEST(HaloTagCodec, RejectsBlockIdsBeyondTheHeaderRange)
    {
        if (sizeof(Index) <= sizeof(std::uint32_t))
        {
            GTEST_SKIP() << "core::Index is not wider than 32 bits on this platform";
        }
        const Index too_large = static_cast<Index>(std::numeric_limits<std::uint32_t>::max()) + 1;
        EXPECT_THROW(BlockId::from_index(too_large), ::InvalidArgument);
        const BlockDomain block(0, 4, 4, 1, 1, 0, 0);
        const int direction = find_direction(LatticeTag::D2Q9, 1, 0, 0);
        ASSERT_GE(direction, 0);
        EXPECT_THROW(HaloTagCodec::make_key(block_id_of(0), block_id_of(static_cast<Index>(-1)),
                                            opencal::lattice_offset(LatticeTag::D2Q9, direction),
                                            HaloAxisMask::All),
                     ::InvalidArgument);
    }

    TEST(HaloTagCodec, HeaderValidatesIdentitiesAndPayloadLength)
    {
        const BlockDomain low(5000, 4, 4, 1, 1, 0, 0);
        const int direction = find_direction(LatticeTag::D2Q9, 1, 0, 0);
        ASSERT_GE(direction, 0);
        const HaloTagKey key = HaloTagCodec::make_key(
            block_id_of(low.block_id()), block_id_of(10001),
            active_flow(LatticeTag::D2Q9, direction, low), HaloAxisMask::ActiveOnly);
        const HaloMessageHeader header =
            HaloTagCodec::make_header(key, block_id_of(low.block_id()), block_id_of(10001), 128);

        EXPECT_EQ(header.source_block, 5000u);
        EXPECT_EQ(header.destination_block, 10001u);
        EXPECT_EQ(header.face_bits, key.face_bits);
        EXPECT_EQ(header.payload_words, 128u);

        EXPECT_NO_THROW(HaloTagCodec::validate_header(header, header, "test"));
        EXPECT_NO_THROW(HaloTagCodec::validate_payload(header, 128, "test"));

        HaloMessageHeader altered = header;
        altered.destination_block = kOtherHighBlockId;
        EXPECT_THROW(HaloTagCodec::validate_header(header, altered, "test"),
                     ::opencal::ConfigValidationFailed);
        altered = header;
        altered.face_bits = header.face_bits ^ 1u;
        EXPECT_THROW(HaloTagCodec::validate_header(header, altered, "test"),
                     ::opencal::ConfigValidationFailed);
        altered = header;
        altered.payload_words = kInvalidPayloadWords;
        EXPECT_THROW(HaloTagCodec::validate_header(header, altered, "test"),
                     ::opencal::ConfigValidationFailed);
        EXPECT_THROW(HaloTagCodec::validate_payload(header, kInvalidPayloadWords, "test"),
                     ::opencal::ConfigValidationFailed);
    }

    TEST(HaloTagCodec, WireHeaderRoundTripsAndRejectsCorruption)
    {
        using opencal::core::real_t;
        const int direction = find_direction(LatticeTag::D2Q9, 1, 0, 0);
        ASSERT_GE(direction, 0);
        const HaloTagKey key = HaloTagCodec::make_key(
            block_id_of(5000), block_id_of(10001),
            opencal::lattice_offset(LatticeTag::D2Q9, direction), HaloAxisMask::ActiveOnly);
        constexpr Index kPayloadWords = 64;
        const HaloMessageHeader expected =
            HaloTagCodec::make_header(key, block_id_of(5000), block_id_of(10001), kPayloadWords);

        const std::size_t header_words = HaloTagCodec::wire_header_words();
        ASSERT_GE(header_words * sizeof(real_t), sizeof(opencal::communication::HaloWireHeader));
        std::vector<real_t> buffer(header_words + static_cast<std::size_t>(kPayloadWords),
                                   real_t(3));
        HaloTagCodec::write_wire_header(buffer.data(), buffer.size(), expected);

        const HaloMessageHeader received =
            HaloTagCodec::read_wire_header(buffer.data(), buffer.size(), "test");
        EXPECT_TRUE(expected == received);
        EXPECT_NO_THROW(
            HaloTagCodec::validate_wire_payload(expected, received, buffer.size(), "test"));

        std::vector<real_t> bad_magic = buffer;
        bad_magic[0] = real_t(0);
        EXPECT_THROW(HaloTagCodec::read_wire_header(bad_magic.data(), bad_magic.size(), "test"),
                     ::opencal::ConfigValidationFailed);

        std::vector<real_t> truncated(header_words - 1, real_t(0));
        EXPECT_THROW(HaloTagCodec::read_wire_header(truncated.data(), truncated.size(), "test"),
                     ::opencal::ConfigValidationFailed);
        EXPECT_THROW(HaloTagCodec::write_wire_header(nullptr, 0, expected),
                     ::opencal::ConfigValidationFailed);
        EXPECT_THROW(HaloTagCodec::write_wire_header(truncated.data(), truncated.size(), expected),
                     ::opencal::ConfigValidationFailed);

        HaloMessageHeader wrong_length = expected;
        wrong_length.payload_words = kInvalidPayloadWords;
        EXPECT_THROW(
            HaloTagCodec::validate_wire_payload(expected, wrong_length, buffer.size(), "test"),
            ::opencal::ConfigValidationFailed);
        EXPECT_THROW(
            HaloTagCodec::validate_wire_payload(expected, received, buffer.size() - 1, "test"),
            ::opencal::ConfigValidationFailed);
    }

} // namespace
