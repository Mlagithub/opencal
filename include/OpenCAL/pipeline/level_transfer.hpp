#pragma once
// ============================================================================
//  level_transfer.hpp — static two-level moment interface synchronizer
// ============================================================================
//
//  A static refinement hierarchy advances each level with its own scheme.  At
//  a coarse sync point the two levels must exchange interface data: fine
//  cells covered by the coarse grid are averaged back (restriction), and fine
//  cells adjacent to coarse cells are filled from the coarse solution
//  (prolongation).  Both operations are the conservative moment transfer, so
//  density and momentum stay consistent across the interface.
//
//  The synchronizer works on whole block memory boxes, including halo layers.
//  Every rank packs its local blocks into a fixed layout, the fixed-layout
//  buffers are all-gathered once per sync point, the transfer runs on the
//  replicated view in deterministic block order, and each rank copies its own
//  blocks back.  Buffers are sized once during construction, so the steady
//  sync path performs no heap allocation.

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/grid_transfer_operator.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/representation/moment/storage.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace opencal::pipeline
{
    namespace level_transfer_detail
    {
        template <class T> inline void append_value(std::vector<char> &out, const T &value)
        {
            const char *bytes = reinterpret_cast<const char *>(&value);
            out.insert(out.end(), bytes, bytes + sizeof(T));
        }

        template <class T> inline T read_value(const char *&cursor, const char *end)
        {
            if (cursor + sizeof(T) > end)
                throw std::runtime_error(
                    "MomentLevelSynchronizer: truncated block metadata stream");
            T value{};
            std::memcpy(&value, cursor, sizeof(T));
            cursor += sizeof(T);
            return value;
        }

        inline int floor_half(int value)
        {
            return value >= 0 ? value / 2 : -((-value + 1) / 2);
        }
    } // namespace level_transfer_detail

    /// Keeps a coarse engine and a fine engine at the same physical time.
    ///
    /// `Engine` is a moment engine exposing `num_local_blocks()` and
    /// `block(index)`.  The coarse engine must hold level-zero blocks and the
    /// fine engine level-one blocks.  When `collective` is false only the
    /// blocks held by this process participate; that mode is used for a local
    /// reference that owns every block of both levels.
    template <class Engine> class MomentLevelSynchronizer
    {
      public:
        using block_t = typename Engine::block_t;
        using view_t = typename block_t::view_t;
        using storage_t = typename block_t::storage_t;
        using layout_t = typename storage_t::layout;

        static constexpr int dim = block_t::dim;
        static constexpr int n_macro = layout_t::n_macro;
        static constexpr int n_pi = layout_t::n_pi;
        static constexpr core::Index kBlockComponents = static_cast<core::Index>(n_macro + n_pi);

        MomentLevelSynchronizer(Engine &coarse_engine, Engine &fine_engine, core::real_t tau_coarse,
                                core::real_t tau_fine, bool collective = true)
            : coarse_engine_(&coarse_engine), fine_engine_(&fine_engine),
              operator_(tau_coarse, tau_fine), collective_(collective)
        {
            static_assert(
                std::is_same_v<
                    std::remove_pointer_t<decltype(std::declval<view_t &>().macro_data())>,
                    core::real_t>,
                "the level synchronizer transfers compute-precision moment storage");
            static_assert(
                std::is_same_v<std::remove_pointer_t<decltype(std::declval<view_t &>().pi_data())>,
                               core::real_t>,
                "the level synchronizer transfers compute-precision moment storage");
            build_layout();
        }

        void synchronize()
        {
            if (pairs_.empty())
                return;
            if (collective_)
            {
                pack_local_blocks(send_buffer_, false);
                communication::global_allgatherv_bytes(
                    send_buffer_.data(), static_cast<int>(send_buffer_.size()),
                    global_buffer_.data(), counts_, displacements_);
            }
            else
            {
                pack_local_blocks(global_buffer_, true);
            }

            for (const BlockPair &pair : pairs_)
                operator_.restrict(fine_grid(pair.fine), fine_field(pair.fine),
                                   coarse_grid(pair.coarse), coarse_field(pair.coarse));
            for (const BlockPair &pair : pairs_)
                operator_.prolongate(coarse_grid(pair.coarse), coarse_field(pair.coarse),
                                     fine_grid(pair.fine), fine_field(pair.fine));

            unpack_local_blocks();
        }

        std::size_t global_block_count() const
        {
            return global_blocks_.size();
        }
        std::size_t pair_count() const
        {
            return pairs_.size();
        }

      private:
        struct LocalMeta
        {
            int level = 0;
            core::Index block_id = 0;
            int engine_index = 0;
            domain::BlockDomain domain;
            std::vector<std::uint8_t> solid;
        };

        struct ParsedBlock
        {
            int level = 0;
            core::Index block_id = 0;
            int owner_rank = 0;
            int engine_index = 0;
            std::size_t local_offset = 0;
            domain::BlockDomain domain;
            std::vector<std::uint8_t> solid;
        };

        struct GlobalBlock
        {
            int level = 0;
            core::Index block_id = 0;
            int owner_rank = 0;
            int engine_index = 0;
            std::size_t local_offset = 0;
            std::size_t global_offset = 0;
            domain::BlockDomain domain;
            std::vector<std::uint8_t> solid;
            communication::GridTransferGrid grid;
            communication::GridTransferMomentField field;
        };

        struct LocalEntry
        {
            int level = 0;
            int engine_index = 0;
            std::size_t block_position = 0;
            std::size_t local_offset = 0;
        };

        struct BlockPair
        {
            std::size_t coarse = 0;
            std::size_t fine = 0;
        };

        static std::size_t block_bytes(const domain::BlockDomain &domain)
        {
            return static_cast<std::size_t>(domain.total_nodes()) *
                   static_cast<std::size_t>(kBlockComponents) * sizeof(core::real_t);
        }

        std::vector<char> serialize_local_meta() const
        {
            std::vector<LocalMeta> local_blocks;
            collect_local_meta(0, *coarse_engine_, local_blocks);
            collect_local_meta(1, *fine_engine_, local_blocks);
            std::sort(local_blocks.begin(), local_blocks.end(),
                      [](const LocalMeta &left, const LocalMeta &right)
                      {
                          if (left.level != right.level)
                              return left.level < right.level;
                          return left.block_id < right.block_id;
                      });

            std::vector<char> frame;
            level_transfer_detail::append_value<std::uint32_t>(
                frame, static_cast<std::uint32_t>(local_blocks.size()));
            for (const LocalMeta &meta : local_blocks)
            {
                level_transfer_detail::append_value<std::int32_t>(
                    frame, static_cast<std::int32_t>(meta.level));
                level_transfer_detail::append_value<std::uint64_t>(
                    frame, static_cast<std::uint64_t>(meta.block_id));
                level_transfer_detail::append_value<std::int32_t>(
                    frame, static_cast<std::int32_t>(meta.engine_index));
                const domain::BlockDomain &domain = meta.domain;
                level_transfer_detail::append_value<std::uint64_t>(
                    frame, static_cast<std::uint64_t>(domain.nx()));
                level_transfer_detail::append_value<std::uint64_t>(
                    frame, static_cast<std::uint64_t>(domain.ny()));
                level_transfer_detail::append_value<std::uint64_t>(
                    frame, static_cast<std::uint64_t>(domain.nz()));
                level_transfer_detail::append_value<std::int32_t>(
                    frame, static_cast<std::int32_t>(domain.halo_x()));
                level_transfer_detail::append_value<std::int32_t>(
                    frame, static_cast<std::int32_t>(domain.halo_y()));
                level_transfer_detail::append_value<std::int32_t>(
                    frame, static_cast<std::int32_t>(domain.halo_z()));
                level_transfer_detail::append_value<std::uint64_t>(
                    frame, static_cast<std::uint64_t>(domain.off_x()));
                level_transfer_detail::append_value<std::uint64_t>(
                    frame, static_cast<std::uint64_t>(domain.off_y()));
                level_transfer_detail::append_value<std::uint64_t>(
                    frame, static_cast<std::uint64_t>(domain.off_z()));
                level_transfer_detail::append_value<std::int32_t>(
                    frame, static_cast<std::int32_t>(domain.level()));
                level_transfer_detail::append_value<std::uint8_t>(
                    frame, static_cast<std::uint8_t>(domain.per_x() ? 1 : 0));
                level_transfer_detail::append_value<std::uint8_t>(
                    frame, static_cast<std::uint8_t>(domain.per_y() ? 1 : 0));
                level_transfer_detail::append_value<std::uint8_t>(
                    frame, static_cast<std::uint8_t>(domain.per_z() ? 1 : 0));
                level_transfer_detail::append_value<std::uint64_t>(
                    frame, static_cast<std::uint64_t>(meta.solid.size()));
                if (!meta.solid.empty())
                {
                    const char *bytes = reinterpret_cast<const char *>(meta.solid.data());
                    frame.insert(frame.end(), bytes, bytes + meta.solid.size());
                }
            }
            return frame;
        }

        static void collect_local_meta(int expected_level, const Engine &engine,
                                       std::vector<LocalMeta> &out)
        {
            const std::size_t count = engine.num_local_blocks();
            for (std::size_t index = 0; index < count; ++index)
            {
                const block_t &block = engine.block(static_cast<int>(index));
                const domain::BlockDomain &domain = block.domain();
                ASSERT_ENSURE(domain.level() == expected_level, ConfigValidationFailed,
                              "MomentLevelSynchronizer",
                              "engine block " + std::to_string(domain.block_id()) +
                                  " has refinement level " + std::to_string(domain.level()) +
                                  ", expected " + std::to_string(expected_level));
                LocalMeta meta;
                meta.level = expected_level;
                meta.block_id = domain.block_id();
                meta.engine_index = static_cast<int>(index);
                meta.domain = domain;
                meta.solid = block.solid;
                out.push_back(std::move(meta));
            }
        }

        std::vector<ParsedBlock> parse_frames(const std::vector<char> &gathered,
                                              std::vector<int> &rank_sizes) const
        {
            std::vector<ParsedBlock> parsed;
            rank_sizes.clear();
            const char *cursor = gathered.data();
            const char *end = gathered.data() + gathered.size();
            int frame_rank = 0;
            while (cursor < end)
            {
                const std::uint64_t frame_size =
                    level_transfer_detail::read_value<std::uint64_t>(cursor, end);
                if (cursor + frame_size > end)
                    throw std::runtime_error("MomentLevelSynchronizer: truncated metadata frame");
                const char *frame_end = cursor + frame_size;
                const std::uint32_t block_count =
                    level_transfer_detail::read_value<std::uint32_t>(cursor, frame_end);
                int rank_bytes = 0;
                for (std::uint32_t block_index = 0; block_index < block_count; ++block_index)
                {
                    ParsedBlock block;
                    block.owner_rank = frame_rank;
                    block.level = static_cast<int>(
                        level_transfer_detail::read_value<std::int32_t>(cursor, frame_end));
                    block.block_id = static_cast<core::Index>(
                        level_transfer_detail::read_value<std::uint64_t>(cursor, frame_end));
                    block.engine_index = static_cast<int>(
                        level_transfer_detail::read_value<std::int32_t>(cursor, frame_end));
                    const std::uint64_t nx =
                        level_transfer_detail::read_value<std::uint64_t>(cursor, frame_end);
                    const std::uint64_t ny =
                        level_transfer_detail::read_value<std::uint64_t>(cursor, frame_end);
                    const std::uint64_t nz =
                        level_transfer_detail::read_value<std::uint64_t>(cursor, frame_end);
                    const int halo_x = static_cast<int>(
                        level_transfer_detail::read_value<std::int32_t>(cursor, frame_end));
                    const int halo_y = static_cast<int>(
                        level_transfer_detail::read_value<std::int32_t>(cursor, frame_end));
                    const int halo_z = static_cast<int>(
                        level_transfer_detail::read_value<std::int32_t>(cursor, frame_end));
                    const std::uint64_t off_x =
                        level_transfer_detail::read_value<std::uint64_t>(cursor, frame_end);
                    const std::uint64_t off_y =
                        level_transfer_detail::read_value<std::uint64_t>(cursor, frame_end);
                    const std::uint64_t off_z =
                        level_transfer_detail::read_value<std::uint64_t>(cursor, frame_end);
                    const int domain_level = static_cast<int>(
                        level_transfer_detail::read_value<std::int32_t>(cursor, frame_end));
                    const bool per_x =
                        level_transfer_detail::read_value<std::uint8_t>(cursor, frame_end) != 0;
                    const bool per_y =
                        level_transfer_detail::read_value<std::uint8_t>(cursor, frame_end) != 0;
                    const bool per_z =
                        level_transfer_detail::read_value<std::uint8_t>(cursor, frame_end) != 0;
                    const std::uint64_t solid_size =
                        level_transfer_detail::read_value<std::uint64_t>(cursor, frame_end);
                    if (cursor + solid_size > frame_end)
                        throw std::runtime_error(
                            "MomentLevelSynchronizer: truncated solid mask in metadata");
                    block.solid.resize(static_cast<std::size_t>(solid_size));
                    if (solid_size != 0)
                    {
                        std::memcpy(block.solid.data(), cursor,
                                    static_cast<std::size_t>(solid_size));
                        cursor += solid_size;
                    }
                    block.domain = domain::BlockDomain(
                        block.block_id, static_cast<core::Index>(nx), static_cast<core::Index>(ny),
                        static_cast<core::Index>(nz), halo_x, halo_y, halo_z,
                        static_cast<core::Index>(off_x), static_cast<core::Index>(off_y),
                        static_cast<core::Index>(off_z), domain_level, per_x, per_y, per_z);
                    ASSERT_ENSURE(block.level == 0 || block.level == 1, ConfigValidationFailed,
                                  "MomentLevelSynchronizer",
                                  "only static two-level transfer (levels 0 and 1) is supported");
                    ASSERT_ENSURE(block.domain.level() == block.level, ConfigValidationFailed,
                                  "MomentLevelSynchronizer",
                                  "block domain level disagrees with its metadata level");
                    const std::size_t bytes = block_bytes(block.domain);
                    block.local_offset = static_cast<std::size_t>(rank_bytes);
                    rank_bytes += static_cast<int>(bytes);
                    parsed.push_back(std::move(block));
                }
                ASSERT_ENSURE(cursor == frame_end, ConfigValidationFailed,
                              "MomentLevelSynchronizer", "metadata frame has trailing bytes");
                cursor = frame_end;
                rank_sizes.push_back(rank_bytes);
                ++frame_rank;
            }
            return parsed;
        }

        void build_layout()
        {
            const std::vector<char> local_meta = serialize_local_meta();
            std::vector<char> gathered;
            if (collective_)
            {
                gathered = communication::global_allgather_framed_bytes(local_meta);
            }
            else
            {
                const std::uint64_t length = static_cast<std::uint64_t>(local_meta.size());
                gathered.resize(sizeof(length) + local_meta.size());
                std::memcpy(gathered.data(), &length, sizeof(length));
                if (!local_meta.empty())
                    std::memcpy(gathered.data() + sizeof(length), local_meta.data(),
                                local_meta.size());
            }

            std::vector<int> rank_sizes;
            std::vector<ParsedBlock> parsed = parse_frames(gathered, rank_sizes);

            counts_.resize(rank_sizes.size());
            displacements_.resize(rank_sizes.size());
            int total_bytes = 0;
            for (std::size_t rank = 0; rank < rank_sizes.size(); ++rank)
            {
                counts_[rank] = rank_sizes[rank];
                displacements_[rank] = total_bytes;
                total_bytes += rank_sizes[rank];
            }

            std::sort(parsed.begin(), parsed.end(),
                      [](const ParsedBlock &left, const ParsedBlock &right)
                      {
                          if (left.level != right.level)
                              return left.level < right.level;
                          return left.block_id < right.block_id;
                      });
            for (std::size_t index = 1; index < parsed.size(); ++index)
            {
                const ParsedBlock &previous = parsed[index - 1];
                const ParsedBlock &current = parsed[index];
                ASSERT_ENSURE(previous.level != current.level ||
                                  previous.block_id != current.block_id,
                              ConfigValidationFailed, "MomentLevelSynchronizer",
                              "duplicate block " + std::to_string(current.block_id) + " at level " +
                                  std::to_string(current.level));
            }

            const int current_rank = collective_ && communication::MpiGuard::instance().enabled()
                                         ? communication::MpiGuard::instance().rank()
                                         : 0;
            global_blocks_.reserve(parsed.size());
            local_entries_.clear();
            for (const ParsedBlock &block : parsed)
            {
                const std::size_t block_position = global_blocks_.size();
                GlobalBlock entry;
                entry.level = block.level;
                entry.block_id = block.block_id;
                entry.owner_rank = block.owner_rank;
                entry.engine_index = block.engine_index;
                entry.local_offset = block.local_offset;
                entry.global_offset =
                    static_cast<std::size_t>(displacements_[block.owner_rank]) + block.local_offset;
                entry.domain = block.domain;
                entry.solid = block.solid;
                global_blocks_.push_back(std::move(entry));
                if (block.owner_rank == current_rank)
                    local_entries_.push_back(LocalEntry{block.level, block.engine_index,
                                                        block_position, block.local_offset});
            }

            global_buffer_.assign(static_cast<std::size_t>(total_bytes), char(0));
            if (collective_)
            {
                const std::size_t local_bytes =
                    current_rank < static_cast<int>(counts_.size())
                        ? static_cast<std::size_t>(counts_[static_cast<std::size_t>(current_rank)])
                        : 0;
                send_buffer_.assign(local_bytes, char(0));
            }

            for (std::size_t index = 0; index < global_blocks_.size(); ++index)
            {
                GlobalBlock &block = global_blocks_[index];
                char *base = global_buffer_.data() + block.global_offset;
                const core::Index nodes = block.domain.total_nodes();
                block.field.macro = reinterpret_cast<core::real_t *>(base);
                block.field.pi = reinterpret_cast<core::real_t *>(
                    base + static_cast<std::size_t>(n_macro) * static_cast<std::size_t>(nodes) *
                               sizeof(core::real_t));
                block.field.num_nodes = nodes;
                block.field.macro_stride = nodes;
                block.field.pi_stride = nodes;
                block.field.dim = dim;
                block.field.n_pi = n_pi;
                block.grid.domain = &block.domain;
                if (!block.solid.empty())
                    block.grid.solid =
                        core::span<const std::uint8_t>(block.solid.data(), block.solid.size());
            }

            std::size_t coarse_count = 0;
            std::size_t fine_count = 0;
            for (const GlobalBlock &block : global_blocks_)
            {
                if (block.level == 0)
                    ++coarse_count;
                else
                    ++fine_count;
            }
            ASSERT_ENSURE(coarse_count > 0 && fine_count > 0, ConfigValidationFailed,
                          "MomentLevelSynchronizer",
                          "a two-level transfer needs at least one block on each level");

            pairs_.clear();
            for (std::size_t coarse = 0; coarse < global_blocks_.size(); ++coarse)
            {
                if (global_blocks_[coarse].level != 0)
                    continue;
                for (std::size_t fine = 0; fine < global_blocks_.size(); ++fine)
                {
                    if (global_blocks_[fine].level != 1)
                        continue;
                    if (boxes_overlap(global_blocks_[coarse].domain, global_blocks_[fine].domain))
                        pairs_.push_back(BlockPair{coarse, fine});
                }
            }
        }

        static bool boxes_overlap(const domain::BlockDomain &coarse_domain,
                                  const domain::BlockDomain &fine_domain)
        {
            std::array<int, 3> coarse_lower{
                static_cast<int>(coarse_domain.off_x()) - coarse_domain.halo_x(),
                static_cast<int>(coarse_domain.off_y()) - coarse_domain.halo_y(),
                static_cast<int>(coarse_domain.off_z()) - coarse_domain.halo_z()};
            std::array<int, 3> coarse_upper{coarse_lower[0] + static_cast<int>(coarse_domain.nx()),
                                            coarse_lower[1] + static_cast<int>(coarse_domain.ny()),
                                            coarse_lower[2] + static_cast<int>(coarse_domain.nz())};
            std::array<int, 3> fine_lower{
                static_cast<int>(fine_domain.off_x()) - fine_domain.halo_x(),
                static_cast<int>(fine_domain.off_y()) - fine_domain.halo_y(),
                static_cast<int>(fine_domain.off_z()) - fine_domain.halo_z()};
            std::array<int, 3> fine_upper{fine_lower[0] + static_cast<int>(fine_domain.nx()),
                                          fine_lower[1] + static_cast<int>(fine_domain.ny()),
                                          fine_lower[2] + static_cast<int>(fine_domain.nz())};

            for (int axis = 0; axis < 3; ++axis)
            {
                const int parent_lower = axis < dim
                                             ? level_transfer_detail::floor_half(fine_lower[axis])
                                             : fine_lower[axis];
                const int parent_upper =
                    axis < dim ? level_transfer_detail::floor_half(fine_upper[axis] - 1) + 1
                               : fine_upper[axis];
                if (!(parent_lower < coarse_upper[axis] && coarse_lower[axis] < parent_upper))
                    return false;
            }
            return true;
        }

        void pack_local_blocks(std::vector<char> &target, bool use_global_layout)
        {
            for (const LocalEntry &entry : local_entries_)
            {
                block_t &block = entry.level == 0 ? coarse_engine_->block(entry.engine_index)
                                                  : fine_engine_->block(entry.engine_index);
                view_t view = block.current_view();
                const core::Index nodes = view.num_nodes();
                const std::size_t bytes_per_component =
                    static_cast<std::size_t>(nodes) * sizeof(core::real_t);
                const std::size_t offset = use_global_layout
                                               ? global_blocks_[entry.block_position].global_offset
                                               : entry.local_offset;
                char *destination = target.data() + offset;
                for (int component = 0; component < n_macro; ++component)
                {
                    const core::real_t *source =
                        view.macro_data() +
                        static_cast<core::Index>(component) * view.macro_stride();
                    std::memcpy(destination +
                                    static_cast<std::size_t>(component) * bytes_per_component,
                                source, bytes_per_component);
                }
                char *pi_destination =
                    destination + static_cast<std::size_t>(n_macro) * bytes_per_component;
                for (int component = 0; component < n_pi; ++component)
                {
                    const core::real_t *source =
                        view.pi_data() + static_cast<core::Index>(component) * view.pi_stride();
                    std::memcpy(pi_destination +
                                    static_cast<std::size_t>(component) * bytes_per_component,
                                source, bytes_per_component);
                }
            }
        }

        void unpack_local_blocks()
        {
            for (const LocalEntry &entry : local_entries_)
            {
                block_t &block = entry.level == 0 ? coarse_engine_->block(entry.engine_index)
                                                  : fine_engine_->block(entry.engine_index);
                view_t view = block.current_view();
                const core::Index nodes = view.num_nodes();
                const std::size_t bytes_per_component =
                    static_cast<std::size_t>(nodes) * sizeof(core::real_t);
                const char *source =
                    global_buffer_.data() + global_blocks_[entry.block_position].global_offset;
                for (int component = 0; component < n_macro; ++component)
                {
                    core::real_t *destination =
                        view.macro_data() +
                        static_cast<core::Index>(component) * view.macro_stride();
                    std::memcpy(destination,
                                source + static_cast<std::size_t>(component) * bytes_per_component,
                                bytes_per_component);
                }
                const char *pi_source =
                    source + static_cast<std::size_t>(n_macro) * bytes_per_component;
                for (int component = 0; component < n_pi; ++component)
                {
                    core::real_t *destination =
                        view.pi_data() + static_cast<core::Index>(component) * view.pi_stride();
                    std::memcpy(destination,
                                pi_source +
                                    static_cast<std::size_t>(component) * bytes_per_component,
                                bytes_per_component);
                }
            }
        }

        const communication::GridTransferGrid &coarse_grid(std::size_t index) const
        {
            return global_blocks_[index].grid;
        }
        communication::GridTransferMomentField &coarse_field(std::size_t index)
        {
            return global_blocks_[index].field;
        }
        const communication::GridTransferGrid &fine_grid(std::size_t index) const
        {
            return global_blocks_[index].grid;
        }
        communication::GridTransferMomentField &fine_field(std::size_t index)
        {
            return global_blocks_[index].field;
        }

        Engine *coarse_engine_ = nullptr;
        Engine *fine_engine_ = nullptr;
        communication::ConservativeGridTransferOperator operator_;
        bool collective_ = true;
        std::vector<GlobalBlock> global_blocks_;
        std::vector<LocalEntry> local_entries_;
        std::vector<BlockPair> pairs_;
        std::vector<int> counts_;
        std::vector<int> displacements_;
        std::vector<char> send_buffer_;
        std::vector<char> global_buffer_;
    };
} // namespace opencal::pipeline
