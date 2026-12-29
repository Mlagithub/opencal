#pragma once

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/io/ICheckpointCodec.hpp>
#include <OpenCAL/io/checksum.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <istream>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace opencal::io
{

    /// File magic shared by every serialized state container.
    inline constexpr std::uint64_t kStateMagic = 0x004154534C41434FULL;
    /// Current version of the unified state container header.
    inline constexpr std::uint32_t kStateVersion = 7;

    enum class StateContainer : std::uint8_t
    {
        Single = 0,
        Assembly = 1
    };

    /// Global grid geometry carried by a state header.
    struct StateGridInfo
    {
        core::Index nx = 0, ny = 0, nz = 0;
        bool periodic_x = false, periodic_y = false, periodic_z = false;
        std::array<core::real_t, 3> domain_min{};
        std::array<core::real_t, 3> spacing{core::real_t(1), core::real_t(1), core::real_t(1)};
    };

    /// Placement and topology of one block inside the global grid.
    struct StateBlockLayout
    {
        core::Index block_id = 0;
        core::Index offset_x = 0, offset_y = 0, offset_z = 0;
        core::Index nx = 0, ny = 0, nz = 0;
        core::Index halo_x = 0, halo_y = 0, halo_z = 0;
        core::Index level = 0;
        bool periodic_x = false, periodic_y = false, periodic_z = false;
    };

    /// Common header of every representation state file.
    struct StateHeader
    {
        std::uint32_t version = kStateVersion;
        std::uint32_t real_size = static_cast<std::uint32_t>(sizeof(core::real_t));
        StateContainer container = StateContainer::Single;
        RepresentationKind representation = RepresentationKind::Pdf;
        std::uint32_t lattice_tag = 0;
        std::uint32_t dimension = 0;
        StateGridInfo grid;
        core::Index step = 0;
        int parity = 0;
        std::uint32_t rank = 0;
        std::uint32_t rank_count = 1;
        std::vector<StateBlockLayout> blocks;
        /// Per-level clocks of a static hierarchy.  Uniform runs leave this
        /// empty; a multi-level run records every scheme's step and parity so
        /// a restart resumes each level at the same point.
        std::vector<core::LevelClock> level_clocks;
    };

    /// Byte sink used by codecs so a checkpoint can be streamed or staged
    /// without materializing an intermediate copy.
    class StateSink
    {
      public:
        virtual ~StateSink() = default;
        virtual void write(const void *data, std::size_t size) = 0;
    };

    /// Byte source paired with StateSink.  `skip` still advances through the
    /// underlying stream so a validation pass consumes exactly the same bytes.
    class StateSource
    {
      public:
        virtual ~StateSource() = default;
        virtual void read(void *data, std::size_t size) = 0;
        virtual void skip(std::size_t size)
        {
            std::array<char, 4096> chunk{};
            while (size != 0)
            {
                const std::size_t count = size < chunk.size() ? size : chunk.size();
                read(chunk.data(), count);
                size -= count;
            }
        }
    };

    template <typename T> inline void write_value(StateSink &sink, const T &value)
    {
        sink.write(&value, sizeof(T));
    }

    template <typename T> inline T read_value(StateSource &source)
    {
        T value{};
        source.read(&value, sizeof(T));
        return value;
    }

    inline void write_real_array(StateSink &sink, const core::real_t *values, std::size_t count)
    {
        sink.write(values, count * sizeof(core::real_t));
    }

    inline void read_real_array(StateSource &source, core::real_t *values, std::size_t count)
    {
        source.read(values, count * sizeof(core::real_t));
    }

    namespace detail
    {
        inline bool same_block_layout(const StateBlockLayout &left, const StateBlockLayout &right)
        {
            return left.block_id == right.block_id && left.offset_x == right.offset_x &&
                   left.offset_y == right.offset_y && left.offset_z == right.offset_z &&
                   left.nx == right.nx && left.ny == right.ny && left.nz == right.nz &&
                   left.halo_x == right.halo_x && left.halo_y == right.halo_y &&
                   left.halo_z == right.halo_z && left.level == right.level &&
                   left.periodic_x == right.periodic_x && left.periodic_y == right.periodic_y &&
                   left.periodic_z == right.periodic_z;
        }

        inline bool same_grid(const StateGridInfo &left, const StateGridInfo &right)
        {
            return left.nx == right.nx && left.ny == right.ny && left.nz == right.nz &&
                   left.periodic_x == right.periodic_x && left.periodic_y == right.periodic_y &&
                   left.periodic_z == right.periodic_z;
        }
    } // namespace detail

    inline std::string state_version_error(std::uint32_t version)
    {
        return "checkpoint: unsupported version " + std::to_string(version) + " (current " +
               std::to_string(kStateVersion) +
               "); older double-buffer PDF checkpoints are incompatible with the "
               "single-buffer layout; restart from scratch, or export the state with the "
               "previous version before upgrading";
    }

    /// Upper bounds applied before any allocation sized from a state file.
    ///
    /// A truncated or corrupted header can declare an arbitrary block, clock,
    /// grid or name count; reserving or constructing from that number turns a
    /// bad input into an allocation failure (or OOM) instead of a clean read
    /// error.  Every count read from the file is checked against these limits
    /// before the corresponding container or string is created.
    inline constexpr std::uint64_t kStateMaxGridExtent = 1ull << 24;
    inline constexpr std::uint32_t kStateMaxBlocks = 4096;
    inline constexpr std::uint32_t kStateMaxLevelClocks = 64;
    inline constexpr std::uint32_t kStateMaxNameLength = 256;
    inline constexpr std::uint32_t kStateMaxRankCount = 1u << 20;

    /// Reject a file-declared count that exceeds its limit before allocation.
    inline void check_state_count(std::uint64_t count, std::uint64_t limit, const char *what)
    {
        if (count > limit)
            throw std::runtime_error(std::string("checkpoint: ") + what + " " +
                                     std::to_string(count) + " exceeds the limit " +
                                     std::to_string(limit));
    }

    /// Read a length-prefixed name after checking its declared length.
    inline std::string read_state_name(StateSource &source)
    {
        const std::uint32_t size = read_value<std::uint32_t>(source);
        check_state_count(size, kStateMaxNameLength, "name length");
        std::string name(size, '\0');
        if (size != 0)
            source.read(name.data(), size);
        return name;
    }

    inline void write_state_header_fields(StateSink &sink, const StateHeader &header)
    {
        write_value<std::uint32_t>(sink, header.real_size);
        const auto container = static_cast<std::uint8_t>(header.container);
        write_value<std::uint8_t>(sink, container);
        const auto representation = static_cast<std::uint8_t>(header.representation);
        write_value<std::uint8_t>(sink, representation);
        write_value<std::uint32_t>(sink, header.lattice_tag);
        write_value<std::uint32_t>(sink, header.dimension);

        write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(header.grid.nx));
        write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(header.grid.ny));
        write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(header.grid.nz));
        const std::uint32_t periodic_mask = (header.grid.periodic_x ? 1u : 0u) |
                                            (header.grid.periodic_y ? 2u : 0u) |
                                            (header.grid.periodic_z ? 4u : 0u);
        write_value<std::uint32_t>(sink, periodic_mask);
        for (int axis = 0; axis < 3; ++axis)
            write_value<core::real_t>(sink, header.grid.domain_min[axis]);
        for (int axis = 0; axis < 3; ++axis)
            write_value<core::real_t>(sink, header.grid.spacing[axis]);

        write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(header.step));
        write_value<std::int32_t>(sink, static_cast<std::int32_t>(header.parity));
        write_value<std::uint32_t>(sink, header.rank);
        write_value<std::uint32_t>(sink, header.rank_count);
        write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(header.blocks.size()));
        for (const auto &block : header.blocks)
        {
            write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(block.block_id));
            write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(block.offset_x));
            write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(block.offset_y));
            write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(block.offset_z));
            write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(block.nx));
            write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(block.ny));
            write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(block.nz));
            write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(block.halo_x));
            write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(block.halo_y));
            write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(block.halo_z));
            write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(block.level));
            const std::uint32_t block_periodic = (block.periodic_x ? 1u : 0u) |
                                                 (block.periodic_y ? 2u : 0u) |
                                                 (block.periodic_z ? 4u : 0u);
            write_value<std::uint32_t>(sink, block_periodic);
        }
        write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(header.level_clocks.size()));
        for (const core::LevelClock &clock : header.level_clocks)
        {
            write_value<std::int32_t>(sink, static_cast<std::int32_t>(clock.level));
            write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(clock.step));
            write_value<std::int32_t>(sink, static_cast<std::int32_t>(clock.parity));
        }
    }

    inline void write_state_header(StateSink &sink, const StateHeader &header)
    {
        write_value<std::uint64_t>(sink, kStateMagic);
        write_value<std::uint32_t>(sink, header.version);
        write_state_header_fields(sink, header);
    }

    inline void read_state_header_fields(StateSource &source, StateHeader &header,
                                         std::uint64_t max_blocks = kStateMaxBlocks)
    {
        header.real_size = read_value<std::uint32_t>(source);
        if (header.real_size != sizeof(core::real_t))
            throw std::runtime_error(
                "state codec: precision mismatch (file=" + std::to_string(header.real_size) +
                " bytes, build=" + std::to_string(sizeof(core::real_t)) + " bytes)");
        header.container = static_cast<StateContainer>(read_value<std::uint8_t>(source));
        header.representation = static_cast<RepresentationKind>(read_value<std::uint8_t>(source));
        header.lattice_tag = read_value<std::uint32_t>(source);
        header.dimension = read_value<std::uint32_t>(source);
        if (header.dimension > 3)
            throw std::runtime_error("state codec: dimension " + std::to_string(header.dimension) +
                                     " exceeds the limit 3");

        header.grid.nx = static_cast<core::Index>(read_value<std::uint64_t>(source));
        header.grid.ny = static_cast<core::Index>(read_value<std::uint64_t>(source));
        header.grid.nz = static_cast<core::Index>(read_value<std::uint64_t>(source));
        check_state_count(header.grid.nx, kStateMaxGridExtent, "grid extent x");
        check_state_count(header.grid.ny, kStateMaxGridExtent, "grid extent y");
        check_state_count(header.grid.nz, kStateMaxGridExtent, "grid extent z");
        const std::uint32_t periodic_mask = read_value<std::uint32_t>(source);
        header.grid.periodic_x = (periodic_mask & 1u) != 0;
        header.grid.periodic_y = (periodic_mask & 2u) != 0;
        header.grid.periodic_z = (periodic_mask & 4u) != 0;
        for (int axis = 0; axis < 3; ++axis)
        {
            header.grid.domain_min[axis] = read_value<core::real_t>(source);
            if (!std::isfinite(static_cast<double>(header.grid.domain_min[axis])))
                throw std::runtime_error("state codec: non-finite domain origin");
        }
        for (int axis = 0; axis < 3; ++axis)
        {
            header.grid.spacing[axis] = read_value<core::real_t>(source);
            if (!std::isfinite(static_cast<double>(header.grid.spacing[axis])))
                throw std::runtime_error("state codec: non-finite grid spacing");
        }

        header.step = static_cast<core::Index>(read_value<std::uint64_t>(source));
        header.parity = static_cast<int>(read_value<std::int32_t>(source));
        header.rank = read_value<std::uint32_t>(source);
        header.rank_count = read_value<std::uint32_t>(source);
        if (header.rank_count == 0 || header.rank_count > kStateMaxRankCount)
            throw std::runtime_error("state codec: rank count " +
                                     std::to_string(header.rank_count) + " exceeds the limit " +
                                     std::to_string(kStateMaxRankCount));
        if (header.rank >= header.rank_count)
            throw std::runtime_error("state codec: rank " + std::to_string(header.rank) +
                                     " is outside rank count " + std::to_string(header.rank_count));
        const std::uint32_t block_count = read_value<std::uint32_t>(source);
        check_state_count(block_count, max_blocks, "block count");
        header.blocks.clear();
        header.blocks.reserve(block_count);
        for (std::uint32_t index = 0; index < block_count; ++index)
        {
            StateBlockLayout block;
            block.block_id = static_cast<core::Index>(read_value<std::uint32_t>(source));
            block.offset_x = static_cast<core::Index>(read_value<std::uint64_t>(source));
            block.offset_y = static_cast<core::Index>(read_value<std::uint64_t>(source));
            block.offset_z = static_cast<core::Index>(read_value<std::uint64_t>(source));
            block.nx = static_cast<core::Index>(read_value<std::uint64_t>(source));
            block.ny = static_cast<core::Index>(read_value<std::uint64_t>(source));
            block.nz = static_cast<core::Index>(read_value<std::uint64_t>(source));
            block.halo_x = static_cast<core::Index>(read_value<std::uint32_t>(source));
            block.halo_y = static_cast<core::Index>(read_value<std::uint32_t>(source));
            block.halo_z = static_cast<core::Index>(read_value<std::uint32_t>(source));
            block.level = static_cast<core::Index>(read_value<std::uint32_t>(source));
            check_state_count(block.offset_x, kStateMaxGridExtent, "block offset x");
            check_state_count(block.offset_y, kStateMaxGridExtent, "block offset y");
            check_state_count(block.offset_z, kStateMaxGridExtent, "block offset z");
            check_state_count(block.nx, kStateMaxGridExtent, "block extent x");
            check_state_count(block.ny, kStateMaxGridExtent, "block extent y");
            check_state_count(block.nz, kStateMaxGridExtent, "block extent z");
            check_state_count(block.halo_x, kStateMaxGridExtent, "block halo x");
            check_state_count(block.halo_y, kStateMaxGridExtent, "block halo y");
            check_state_count(block.halo_z, kStateMaxGridExtent, "block halo z");
            check_state_count(block.level, kStateMaxLevelClocks, "block level");
            const std::uint32_t block_periodic = read_value<std::uint32_t>(source);
            block.periodic_x = (block_periodic & 1u) != 0;
            block.periodic_y = (block_periodic & 2u) != 0;
            block.periodic_z = (block_periodic & 4u) != 0;
            header.blocks.push_back(block);
        }
        const std::uint32_t level_clock_count = read_value<std::uint32_t>(source);
        check_state_count(level_clock_count, kStateMaxLevelClocks, "level clock count");
        header.level_clocks.clear();
        header.level_clocks.reserve(level_clock_count);
        for (std::uint32_t index = 0; index < level_clock_count; ++index)
        {
            core::LevelClock clock;
            clock.level = static_cast<int>(read_value<std::int32_t>(source));
            clock.step = static_cast<core::Index>(read_value<std::uint64_t>(source));
            clock.parity = static_cast<int>(read_value<std::int32_t>(source));
            header.level_clocks.push_back(clock);
        }
    }

    inline StateHeader read_state_header(StateSource &source,
                                         std::uint64_t max_blocks = kStateMaxBlocks)
    {
        const std::uint64_t magic = read_value<std::uint64_t>(source);
        if (magic != kStateMagic)
            throw std::runtime_error("state codec: bad magic");
        StateHeader header;
        header.version = read_value<std::uint32_t>(source);
        read_state_header_fields(source, header, max_blocks);
        return header;
    }

    class OstreamStateSink final : public StateSink
    {
      public:
        explicit OstreamStateSink(std::ostream &out) : out_(out)
        {
        }

        void write(const void *data, std::size_t size) override
        {
            out_.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
            if (!out_)
                throw std::runtime_error("state codec: write failed");
        }

      private:
        std::ostream &out_;
    };

    class IstreamStateSource final : public StateSource
    {
      public:
        explicit IstreamStateSource(std::istream &in) : in_(in)
        {
        }

        void read(void *data, std::size_t size) override
        {
            in_.read(static_cast<char *>(data), static_cast<std::streamsize>(size));
            if (!in_)
                throw std::runtime_error("state codec: truncated stream");
        }

      private:
        std::istream &in_;
    };

    class ChecksumSink final : public StateSink
    {
      public:
        explicit ChecksumSink(StateSink &sink,
                              ChecksumAlgorithm algorithm = ChecksumAlgorithm::Crc64)
            : sink_(sink), checksum_(algorithm)
        {
        }

        void write(const void *data, std::size_t size) override
        {
            sink_.write(data, size);
            checksum_.update(data, size);
        }

        std::uint64_t checksum() const
        {
            return checksum_.value();
        }

      private:
        StateSink &sink_;
        Checksum checksum_;
    };

    class ChecksumSource final : public StateSource
    {
      public:
        explicit ChecksumSource(StateSource &source,
                                ChecksumAlgorithm algorithm = ChecksumAlgorithm::Crc64)
            : source_(source), checksum_(algorithm)
        {
        }

        void feed(const void *data, std::size_t size)
        {
            checksum_.update(data, size);
        }

        void read(void *data, std::size_t size) override
        {
            source_.read(data, size);
            checksum_.update(data, size);
        }

        void skip(std::size_t size) override
        {
            std::array<char, 4096> chunk{};
            while (size != 0)
            {
                const std::size_t count = size < chunk.size() ? size : chunk.size();
                source_.read(chunk.data(), count);
                checksum_.update(chunk.data(), count);
                size -= count;
            }
        }

        std::uint64_t checksum() const
        {
            return checksum_.value();
        }

      private:
        StateSource &source_;
        Checksum checksum_;
    };

    /**
     * @brief Serializes one representation's state under a shared header.
     *
     * The header records format version, grid, clock, representation kind and
     * block layout; the derived codec owns only the representation payload.
     * Field names and ordering live in the representation codec so checkpoint
     * restart and field-snapshot export read the same definition.
     */
    class IStateCodec : public ICheckpointCodec
    {
      public:
        RepresentationKind representation() const override
        {
            return header().representation;
        }

        /// Header describing the bound state as it should be written.
        virtual StateHeader header() const = 0;

        /// Reject a file header that does not describe the bound state.
        virtual void validate_header(const StateHeader &file) const = 0;

        /// Write the representation payload (no header, no trailer).
        virtual void write_payload(StateSink &sink) const = 0;

        /// Read the representation payload; `apply == false` validates and
        /// consumes bytes without modifying the bound state.
        virtual void read_payload(StateSource &source, const StateHeader &file, bool apply) = 0;

        /// Commit the clock/parity carried by a validated header.
        virtual void apply_header(const StateHeader &file) = 0;

        /// Representation-neutral field view used by field snapshot export.
        virtual std::optional<domain::AnyFieldView> field_snapshot() const = 0;

        void write(std::ostream &out) const override
        {
            OstreamStateSink raw(out);
            ChecksumSink sink(raw);
            write_state_header(sink, header());
            write_payload(sink);
            const std::uint64_t checksum = sink.checksum();
            raw.write(&checksum, sizeof(checksum));
        }

        void read(std::istream &in) override
        {
            const std::streampos start = in.tellg();
            if (start < std::streampos(0))
                throw std::runtime_error("state codec: input stream is not seekable");
            auto read_once = [&](bool apply)
            {
                IstreamStateSource raw(in);
                const std::uint64_t magic = read_value<std::uint64_t>(raw);
                const std::uint32_t version = read_value<std::uint32_t>(raw);
                if (magic != kStateMagic)
                    throw std::runtime_error("state codec: bad magic");
                if (version != kStateVersion)
                    throw std::runtime_error(state_version_error(version));
                read_current_format(raw, magic, version, apply);
            };
            // Validate the complete byte stream, including the trailing
            // checksum, before a second pass commits any state.
            read_once(false);
            in.clear();
            in.seekg(start);
            if (!in)
                throw std::runtime_error("state codec: cannot rewind input stream");
            read_once(true);
        }

      protected:
        void read_current_format(StateSource &raw, std::uint64_t magic, std::uint32_t version,
                                 bool apply)
        {
            ChecksumSource source(raw);
            source.feed(&magic, sizeof(magic));
            source.feed(&version, sizeof(version));
            StateHeader file;
            file.version = version;
            read_state_header_fields(source, file);
            validate_header(file);
            read_payload(source, file, apply);
            const std::uint64_t stored = read_value<std::uint64_t>(raw);
            if (stored != source.checksum())
                throw std::runtime_error("state codec: checksum mismatch");
            if (apply)
                apply_header(file);
        }
    };

} // namespace opencal::io
