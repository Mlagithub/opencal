#pragma once

// Versioned, bounds-checked metadata byte codec shared by level synchronizers.
//
// Each rank frame encodes:
//   [magic: u32][version: u32][block_count: u32][records...]
// Entries are sorted by (level, block_id) before serialization so gathered
// layouts are independent of local insertion order.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_geometry.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace opencal::communication
{

    inline constexpr std::uint32_t kLevelMetaMagic = 0x4F434C4Du; // "OCLM"
    inline constexpr std::uint32_t kLevelMetaVersion = 1u;
    inline constexpr std::uint32_t kMaxLevelMetaBlocks = 1u << 20;
    inline constexpr std::uint64_t kMaxLevelMetaSolidBytes = 1ull << 30;

    struct LevelBlockMeta
    {
        int level = 0;
        int owner_rank = 0;
        core::Index block_id = 0;
        std::size_t local_index = 0;
        domain::BlockDomain domain{};
        std::vector<std::uint8_t> solid;
    };

    namespace level_meta_detail
    {
        template <class T> inline void append_pod(std::vector<char> &out, const T &value)
        {
            const char *bytes = reinterpret_cast<const char *>(&value);
            out.insert(out.end(), bytes, bytes + sizeof(T));
        }

        template <class T>
        inline T read_pod(const char *&cursor, const char *end, const char *context)
        {
            if (static_cast<std::size_t>(end - cursor) < sizeof(T))
            {
                throw std::runtime_error(std::string(context) + ": truncated metadata stream");
            }
            T value{};
            std::memcpy(&value, cursor, sizeof(T));
            cursor += sizeof(T);
            return value;
        }
    } // namespace level_meta_detail

    /// Serialize one rank's level-block metadata into a versioned frame.
    ///
    /// Entries are sorted canonically by (level, block_id) before encoding.
    inline std::vector<char> serialize_level_meta_frame(std::vector<LevelBlockMeta> entries)
    {
        if (entries.size() > kMaxLevelMetaBlocks)
        {
            throw std::runtime_error("LevelMetaCodec: block count exceeds maximum limit");
        }
        std::sort(entries.begin(), entries.end(),
                  [](const LevelBlockMeta &left, const LevelBlockMeta &right)
                  {
                      if (left.level != right.level)
                      {
                          return left.level < right.level;
                      }
                      return left.block_id < right.block_id;
                  });

        std::vector<char> frame;
        level_meta_detail::append_pod<std::uint32_t>(frame, kLevelMetaMagic);
        level_meta_detail::append_pod<std::uint32_t>(frame, kLevelMetaVersion);
        level_meta_detail::append_pod<std::uint32_t>(frame,
                                                     static_cast<std::uint32_t>(entries.size()));
        for (const LevelBlockMeta &entry : entries)
        {
            if (entry.solid.size() > kMaxLevelMetaSolidBytes)
            {
                throw std::runtime_error("LevelMetaCodec: solid mask exceeds maximum limit");
            }
            level_meta_detail::append_pod<std::int32_t>(frame,
                                                        static_cast<std::int32_t>(entry.level));
            level_meta_detail::append_pod<std::uint64_t>(
                frame, static_cast<std::uint64_t>(entry.block_id));
            level_meta_detail::append_pod<std::int32_t>(
                frame, static_cast<std::int32_t>(entry.local_index));
            const domain::BlockDomain &domain = entry.domain;
            level_meta_detail::append_pod<std::uint64_t>(frame,
                                                         static_cast<std::uint64_t>(domain.nx()));
            level_meta_detail::append_pod<std::uint64_t>(frame,
                                                         static_cast<std::uint64_t>(domain.ny()));
            level_meta_detail::append_pod<std::uint64_t>(frame,
                                                         static_cast<std::uint64_t>(domain.nz()));
            level_meta_detail::append_pod<std::int32_t>(frame,
                                                        static_cast<std::int32_t>(domain.halo_x()));
            level_meta_detail::append_pod<std::int32_t>(frame,
                                                        static_cast<std::int32_t>(domain.halo_y()));
            level_meta_detail::append_pod<std::int32_t>(frame,
                                                        static_cast<std::int32_t>(domain.halo_z()));
            level_meta_detail::append_pod<std::uint64_t>(
                frame, static_cast<std::uint64_t>(domain.off_x()));
            level_meta_detail::append_pod<std::uint64_t>(
                frame, static_cast<std::uint64_t>(domain.off_y()));
            level_meta_detail::append_pod<std::uint64_t>(
                frame, static_cast<std::uint64_t>(domain.off_z()));
            level_meta_detail::append_pod<std::int32_t>(frame,
                                                        static_cast<std::int32_t>(domain.level()));
            level_meta_detail::append_pod<std::uint8_t>(
                frame, static_cast<std::uint8_t>(domain.per_x() ? 1 : 0));
            level_meta_detail::append_pod<std::uint8_t>(
                frame, static_cast<std::uint8_t>(domain.per_y() ? 1 : 0));
            level_meta_detail::append_pod<std::uint8_t>(
                frame, static_cast<std::uint8_t>(domain.per_z() ? 1 : 0));
            level_meta_detail::append_pod<std::uint64_t>(
                frame, static_cast<std::uint64_t>(entry.solid.size()));
            if (!entry.solid.empty())
            {
                const char *bytes = reinterpret_cast<const char *>(entry.solid.data());
                frame.insert(frame.end(), bytes, bytes + entry.solid.size());
            }
        }
        return frame;
    }

    /// Decode a length-prefixed sequence of versioned rank metadata frames.
    ///
    /// Rejects bad magic, unsupported version, oversized counts, truncated
    /// payloads, and trailing bytes inside any rank frame.
    inline std::vector<LevelBlockMeta> parse_level_meta_frames(const std::vector<char> &gathered,
                                                               const char *context = "LevelMeta")
    {
        std::vector<LevelBlockMeta> parsed;
        const char *cursor = gathered.data();
        const char *end = gathered.data() + gathered.size();
        int frame_rank = 0;
        while (cursor < end)
        {
            const std::uint64_t frame_size =
                level_meta_detail::read_pod<std::uint64_t>(cursor, end, context);
            if (static_cast<std::uint64_t>(end - cursor) < frame_size)
            {
                throw std::runtime_error(std::string(context) + ": truncated metadata frame");
            }
            const char *frame_end = cursor + frame_size;
            const std::uint32_t magic =
                level_meta_detail::read_pod<std::uint32_t>(cursor, frame_end, context);
            if (magic != kLevelMetaMagic)
            {
                throw std::runtime_error(std::string(context) + ": invalid metadata magic");
            }
            const std::uint32_t version =
                level_meta_detail::read_pod<std::uint32_t>(cursor, frame_end, context);
            if (version != kLevelMetaVersion)
            {
                throw std::runtime_error(std::string(context) + ": unsupported metadata version");
            }
            const std::uint32_t block_count =
                level_meta_detail::read_pod<std::uint32_t>(cursor, frame_end, context);
            if (block_count > kMaxLevelMetaBlocks)
            {
                throw std::runtime_error(std::string(context) +
                                         ": metadata block count exceeds limit");
            }

            for (std::uint32_t block_index = 0; block_index < block_count; ++block_index)
            {
                LevelBlockMeta block;
                block.owner_rank = frame_rank;
                block.level = static_cast<int>(
                    level_meta_detail::read_pod<std::int32_t>(cursor, frame_end, context));
                block.block_id = static_cast<core::Index>(
                    level_meta_detail::read_pod<std::uint64_t>(cursor, frame_end, context));
                block.local_index = static_cast<std::size_t>(
                    level_meta_detail::read_pod<std::int32_t>(cursor, frame_end, context));
                const std::uint64_t nx =
                    level_meta_detail::read_pod<std::uint64_t>(cursor, frame_end, context);
                const std::uint64_t ny =
                    level_meta_detail::read_pod<std::uint64_t>(cursor, frame_end, context);
                const std::uint64_t nz =
                    level_meta_detail::read_pod<std::uint64_t>(cursor, frame_end, context);
                const int halo_x = static_cast<int>(
                    level_meta_detail::read_pod<std::int32_t>(cursor, frame_end, context));
                const int halo_y = static_cast<int>(
                    level_meta_detail::read_pod<std::int32_t>(cursor, frame_end, context));
                const int halo_z = static_cast<int>(
                    level_meta_detail::read_pod<std::int32_t>(cursor, frame_end, context));
                const std::uint64_t off_x =
                    level_meta_detail::read_pod<std::uint64_t>(cursor, frame_end, context);
                const std::uint64_t off_y =
                    level_meta_detail::read_pod<std::uint64_t>(cursor, frame_end, context);
                const std::uint64_t off_z =
                    level_meta_detail::read_pod<std::uint64_t>(cursor, frame_end, context);
                const int domain_level = static_cast<int>(
                    level_meta_detail::read_pod<std::int32_t>(cursor, frame_end, context));
                const bool per_x =
                    level_meta_detail::read_pod<std::uint8_t>(cursor, frame_end, context) != 0;
                const bool per_y =
                    level_meta_detail::read_pod<std::uint8_t>(cursor, frame_end, context) != 0;
                const bool per_z =
                    level_meta_detail::read_pod<std::uint8_t>(cursor, frame_end, context) != 0;
                const std::uint64_t solid_size =
                    level_meta_detail::read_pod<std::uint64_t>(cursor, frame_end, context);
                if (solid_size > kMaxLevelMetaSolidBytes)
                {
                    throw std::runtime_error(std::string(context) +
                                             ": metadata solid mask exceeds limit");
                }
                if (static_cast<std::uint64_t>(frame_end - cursor) < solid_size)
                {
                    throw std::runtime_error(std::string(context) +
                                             ": truncated solid mask in metadata");
                }
                block.solid.resize(static_cast<std::size_t>(solid_size));
                if (solid_size != 0)
                {
                    std::memcpy(block.solid.data(), cursor, static_cast<std::size_t>(solid_size));
                    cursor += solid_size;
                }
                block.domain = domain::BlockDomain(
                    block.block_id, static_cast<core::Index>(nx), static_cast<core::Index>(ny),
                    static_cast<core::Index>(nz), halo_x, halo_y, halo_z,
                    static_cast<core::Index>(off_x), static_cast<core::Index>(off_y),
                    static_cast<core::Index>(off_z), domain_level, per_x, per_y, per_z);
                parsed.push_back(std::move(block));
            }
            if (cursor != frame_end)
            {
                throw std::runtime_error(std::string(context) +
                                         ": metadata frame has trailing bytes");
            }
            cursor = frame_end;
            ++frame_rank;
        }
        return parsed;
    }

} // namespace opencal::communication
