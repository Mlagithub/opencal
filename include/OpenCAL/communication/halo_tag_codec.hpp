#pragma once
// ============================================================================
//  halo_tag_codec.hpp — symmetric halo message tags and wire headers
// ============================================================================
//
//  Both sides of a block pair must derive the same tag for one message,
//  otherwise a receive can match the wrong send and place another face's
//  values into a ghost layer.  Keys identify the unordered block pair, the
//  normalised flow signature and the axis-masking mode; tags are assigned
//  per peer rank from the complete sorted key set, so both ranks sharing the
//  same halos obtain the same small tag range without depending on local
//  iteration order or on a fixed block-id range.
//
//  Each halo message carries a fixed-size wire header in front of its payload.
//  The receiver parses and validates that header before decoding any payload
//  word, so a mismatched peer, face or truncated buffer fails immediately.

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_id.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace opencal::communication
{

    /// Which flow components contribute to the face signature of a halo key.
    enum class HaloAxisMask : std::uint8_t
    {
        All = 0,
        ActiveOnly = 1
    };

    /// Symmetric message identity shared by the two ends of one block pair.
    struct HaloTagKey
    {
        std::uint32_t low_block = 0;
        std::uint32_t high_block = 0;
        std::uint32_t face_bits = 0;
        HaloAxisMask axis_mask = HaloAxisMask::All;

        friend bool operator==(const HaloTagKey &lhs, const HaloTagKey &rhs) noexcept
        {
            return lhs.low_block == rhs.low_block && lhs.high_block == rhs.high_block &&
                   lhs.face_bits == rhs.face_bits && lhs.axis_mask == rhs.axis_mask;
        }

        friend bool operator<(const HaloTagKey &lhs, const HaloTagKey &rhs) noexcept
        {
            if (lhs.low_block != rhs.low_block)
                return lhs.low_block < rhs.low_block;
            if (lhs.high_block != rhs.high_block)
                return lhs.high_block < rhs.high_block;
            if (lhs.face_bits != rhs.face_bits)
                return lhs.face_bits < rhs.face_bits;
            return lhs.axis_mask < rhs.axis_mask;
        }
    };

    /// Logical envelope of one halo message.
    struct HaloMessageHeader
    {
        std::uint32_t source_block = 0;
        std::uint32_t destination_block = 0;
        std::uint32_t face_bits = 0;
        std::uint32_t payload_words = 0;

        friend bool operator==(const HaloMessageHeader &lhs, const HaloMessageHeader &rhs) noexcept
        {
            return lhs.source_block == rhs.source_block &&
                   lhs.destination_block == rhs.destination_block &&
                   lhs.face_bits == rhs.face_bits && lhs.payload_words == rhs.payload_words;
        }
    };

    /// Fixed-size header placed at the front of every wire buffer.
    ///
    /// Every field is 32-bit so the layout has no implicit padding and is
    /// identical on both ends of a transfer; magic and version reject a
    /// truncated, stale or foreign message before any payload is decoded.
    struct HaloWireHeader
    {
        std::uint32_t magic = 0;
        std::uint32_t version = 0;
        std::uint32_t source_block = 0;
        std::uint32_t destination_block = 0;
        std::uint32_t face_bits = 0;
        std::uint32_t payload_words = 0;
    };

    static_assert(sizeof(HaloWireHeader) == 24, "wire header must have six packed 32-bit fields");
    static_assert(std::is_trivially_copyable_v<HaloWireHeader>);

    class HaloTagCodec
    {
      public:
        /// MPI standard guarantees tags up to at least 32767; transports may
        /// report a larger implementation limit.
        static constexpr int kDefaultTagUpperBound = 32767;
        static constexpr std::uint32_t kWireMagic = 0x4F43414Cu;
        static constexpr std::uint32_t kWireVersion = 1u;
        static constexpr int kBitsPerAxis = 2;
        static constexpr int kAxisCount = 3;

        /// 头部的 real_t 字数：发送和接收缓冲都把头部放在最前面。
        static constexpr std::size_t wire_header_words() noexcept
        {
            return (sizeof(HaloWireHeader) + sizeof(core::real_t) - 1) / sizeof(core::real_t);
        }

        /// 面方向便捷重载：用 FaceDirection 表达单面方向。
        static inline HaloTagKey make_key(domain::BlockId source_block,
                                          domain::BlockId destination_block,
                                          core::FaceDirection direction, HaloAxisMask axis_mask)
        {
            return make_key(source_block, destination_block, core::offset(direction), axis_mask);
        }

        /// Build the symmetric identity for one directional halo message.
        ///
        /// `flow_offset` 表示跨过该 halo 的晶格位移，每个分量必须是 {-1, 0, 1}
        /// 内的单位步长且不能全零；纯面 halo 可直接使用 FaceDirection 重载。
        /// 位移按下标较小的块指向较大的块归一化，使两端得到同一个面签名。
        static inline HaloTagKey make_key(domain::BlockId source_block,
                                          domain::BlockId destination_block,
                                          const core::LatticeIndex &flow_offset,
                                          HaloAxisMask axis_mask)
        {
            ASSERT_ENSURE(flow_offset.x >= -1 && flow_offset.x <= 1 && flow_offset.y >= -1 &&
                              flow_offset.y <= 1 && flow_offset.z >= -1 && flow_offset.z <= 1,
                          InvalidArgument, "HaloTagCodec",
                          "flow offset components must be lattice unit steps in {-1, 0, 1}");
            ASSERT_ENSURE(flow_offset.x != 0 || flow_offset.y != 0 || flow_offset.z != 0,
                          InvalidArgument, "HaloTagCodec",
                          "flow offset must identify at least one active axis");
            const std::uint32_t source_value = source_block.value();
            const std::uint32_t destination_value = destination_block.value();

            int flow[kAxisCount] = {flow_offset.x, flow_offset.y, flow_offset.z};
            if (source_value > destination_value)
            {
                flow[0] = -flow[0];
                flow[1] = -flow[1];
                flow[2] = -flow[2];
            }

            std::uint32_t face_bits = 0;
            for (int axis = 0; axis < kAxisCount; ++axis)
            {
                if (flow[axis] == 0)
                    continue;
                const std::uint32_t sign = flow[axis] > 0 ? 1u : 2u;
                face_bits |= sign << (kBitsPerAxis * axis);
            }

            HaloTagKey key;
            key.low_block = std::min(source_value, destination_value);
            key.high_block = std::max(source_value, destination_value);
            key.face_bits = face_bits;
            key.axis_mask = axis_mask;
            return key;
        }

        /// Assign deterministic tags 1..N to one peer rank's complete key set.
        ///
        /// Both ranks of a peer pair hold the same key set and therefore obtain
        /// the same key -> tag mapping by sorting the keys.  Duplicate keys and
        /// sets larger than the transport's tag bound are rejected during init.
        static inline std::vector<int> assign_tags(const std::vector<HaloTagKey> &keys,
                                                   int tag_upper_bound)
        {
            if (tag_upper_bound < 1)
                throw ConfigValidationFailed("HaloTagCodec",
                                             "tag upper bound must be positive, got " +
                                                 std::to_string(tag_upper_bound));
            if (keys.size() > static_cast<std::size_t>(tag_upper_bound))
                throw ConfigValidationFailed(
                    "HaloTagCodec", std::to_string(keys.size()) +
                                        " halo messages exceed the transport tag upper bound " +
                                        std::to_string(tag_upper_bound));

            std::vector<HaloTagKey> ordered = keys;
            std::sort(ordered.begin(), ordered.end());
            for (std::size_t i = 1; i < ordered.size(); ++i)
            {
                if (ordered[i] == ordered[i - 1])
                    throw ConfigValidationFailed("HaloTagCodec",
                                                 "duplicate halo key for block pair [" +
                                                     std::to_string(ordered[i].low_block) + ", " +
                                                     std::to_string(ordered[i].high_block) + "]");
            }

            std::vector<int> tags;
            tags.reserve(keys.size());
            for (const auto &key : keys)
            {
                const auto it = std::lower_bound(ordered.begin(), ordered.end(), key);
                tags.push_back(static_cast<int>(it - ordered.begin()) + 1);
            }
            return tags;
        }

        /// 对一组 key 求排序无关的摘要，供跨 rank 对称性校验比较。
        static inline std::uint64_t key_set_digest(const std::vector<HaloTagKey> &keys)
        {
            std::vector<HaloTagKey> ordered = keys;
            std::sort(ordered.begin(), ordered.end());
            std::uint64_t digest = 1469598103934665603ull;
            for (const auto &key : ordered)
            {
                digest = mix(digest, key.low_block);
                digest = mix(digest, key.high_block);
                digest = mix(digest, key.face_bits);
                digest = mix(digest, static_cast<std::uint32_t>(key.axis_mask));
            }
            return digest;
        }

        /// Build the validated envelope of one planned halo message.
        static inline HaloMessageHeader make_header(const HaloTagKey &key,
                                                    domain::BlockId source_block,
                                                    domain::BlockId destination_block,
                                                    std::size_t payload_words)
        {
            if (payload_words > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
                throw ConfigValidationFailed("HaloTagCodec",
                                             "halo payload exceeds the header word range");
            HaloMessageHeader header;
            header.source_block = source_block.value();
            header.destination_block = destination_block.value();
            header.face_bits = key.face_bits;
            header.payload_words = static_cast<std::uint32_t>(payload_words);
            return header;
        }

        /// Validate a planned header against the expected current state.
        static inline void validate_header(const HaloMessageHeader &expected,
                                           const HaloMessageHeader &actual, const char *context)
        {
            if (!(expected == actual))
                throw ConfigValidationFailed(
                    context ? context : "HaloMessageHeader",
                    "header mismatch (expected source block " +
                        std::to_string(expected.source_block) + ", destination block " +
                        std::to_string(expected.destination_block) + ", face bits " +
                        std::to_string(expected.face_bits) + ", payload words " +
                        std::to_string(expected.payload_words) + "; got source block " +
                        std::to_string(actual.source_block) + ", destination block " +
                        std::to_string(actual.destination_block) + ", face bits " +
                        std::to_string(actual.face_bits) + ", payload words " +
                        std::to_string(actual.payload_words) + ")");
        }

        /// Validate that a buffer owns exactly the payload words in the header.
        static inline void validate_payload(const HaloMessageHeader &header,
                                            std::size_t payload_words, const char *context)
        {
            if (payload_words != static_cast<std::size_t>(header.payload_words))
                throw ConfigValidationFailed(
                    context ? context : "HaloMessageHeader",
                    "payload mismatch for block " + std::to_string(header.source_block) + " -> " +
                        std::to_string(header.destination_block) + ": header declares " +
                        std::to_string(header.payload_words) + " words but buffer holds " +
                        std::to_string(payload_words) + " words");
        }

        /// 把一个消息头写入发送缓冲开头，供对端在解码前先校验。
        static inline void write_wire_header(core::real_t *buffer, std::size_t buffer_words,
                                             const HaloMessageHeader &header)
        {
            if (buffer == nullptr || buffer_words < wire_header_words())
                throw ConfigValidationFailed("HaloTagCodec",
                                             "wire header does not fit into the halo buffer");
            HaloWireHeader wire;
            wire.magic = kWireMagic;
            wire.version = kWireVersion;
            wire.source_block = header.source_block;
            wire.destination_block = header.destination_block;
            wire.face_bits = header.face_bits;
            wire.payload_words = header.payload_words;
            std::memset(buffer, 0, wire_header_words() * sizeof(core::real_t));
            std::memcpy(buffer, &wire, sizeof(wire));
        }

        /// 从接收缓冲开头解析消息头；magic/version 不符时立即失败。
        static inline HaloMessageHeader read_wire_header(const core::real_t *buffer,
                                                         std::size_t buffer_words,
                                                         const char *context)
        {
            const char *label = context ? context : "HaloTagCodec";
            if (buffer == nullptr || buffer_words < wire_header_words())
                throw ConfigValidationFailed(
                    label, "receive buffer is too small to hold a halo wire header");
            HaloWireHeader wire;
            std::memcpy(&wire, buffer, sizeof(wire));
            if (wire.magic != kWireMagic)
                throw ConfigValidationFailed(label, "wire header magic mismatch (got " +
                                                        std::to_string(wire.magic) + ")");
            if (wire.version != kWireVersion)
                throw ConfigValidationFailed(label, "wire header version mismatch (expected " +
                                                        std::to_string(kWireVersion) + ", got " +
                                                        std::to_string(wire.version) + ")");
            HaloMessageHeader header;
            header.source_block = wire.source_block;
            header.destination_block = wire.destination_block;
            header.face_bits = wire.face_bits;
            header.payload_words = wire.payload_words;
            return header;
        }

        /// 接收侧完整校验：头部字段、头部声明长度与缓冲容量都必须匹配期望。
        static inline void validate_wire_payload(const HaloMessageHeader &expected,
                                                 const HaloMessageHeader &received,
                                                 std::size_t buffer_words, const char *context)
        {
            validate_header(expected, received, context);
            if (buffer_words < wire_header_words())
                throw ConfigValidationFailed(
                    context ? context : "HaloTagCodec",
                    "receive buffer is too small to hold a halo wire header");
            validate_payload(received, buffer_words - wire_header_words(), context);
        }

      private:
        static inline std::uint64_t mix(std::uint64_t digest, std::uint32_t value) noexcept
        {
            for (int shift = 0; shift < 32; shift += 8)
            {
                digest ^= static_cast<std::uint64_t>((value >> shift) & 0xFFu);
                digest *= 1099511628211ull;
            }
            return digest;
        }
    };

} // namespace opencal::communication
