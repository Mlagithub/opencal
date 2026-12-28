#pragma once
// ============================================================================
//  level_transfer.hpp — static two-level moment interface synchronizer
// ============================================================================
//
//  A static refinement hierarchy advances each level with its own scheme.  At
//  a coarse sync point the two levels exchange interface data only: the coarse
//  cells on the boundary of the refined region (restriction) and the fine
//  cells adjacent to the coarse-only region, including the fine ghost layer
//  (prolongation).  Deep interior cells of each level evolve independently.
//
//  The exchange never collects whole blocks on every rank.  Every rank packs
//  only the interface entries it sends and receives, so the per-rank buffer is
//  proportional to the coarse/fine interface area.  The metadata needed to
//  locate interface cells is exchanged once during construction; the steady
//  synchronize path performs no allocation.
//
//  The transfer itself reuses the conservative ratio-two operator in
//  grid_transfer_operator.hpp: restriction averages the fine children of an
//  interface coarse cell and prolongation reconstructs the fine interface
//  cells from the coarse stencil.  The same operation is used at the midpoint
//  of the fine substep cycle with a linear blend of the coarse state before
//  and after the coarse step.

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/grid_transfer_operator.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/representation/moment/storage.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <unordered_map>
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

        struct CoordKey
        {
            int x = 0;
            int y = 0;
            int z = 0;
            bool operator==(const CoordKey &other) const noexcept
            {
                return x == other.x && y == other.y && z == other.z;
            }
        };

        struct CoordHash
        {
            std::size_t operator()(const CoordKey &key) const noexcept
            {
                std::size_t seed = static_cast<std::size_t>(key.x);
                seed = seed * 1000003u + static_cast<std::size_t>(key.y);
                seed = seed * 1000003u + static_cast<std::size_t>(key.z);
                return seed;
            }
        };

        inline core::real_t axis_offset_weight(int side, int offset)
        {
            if (offset == 0)
                return core::real_t(1);
            const core::real_t magnitude = core::real_t(1) / core::real_t(8);
            if (side == 0)
                return offset < 0 ? magnitude : -magnitude;
            return offset < 0 ? -magnitude : magnitude;
        }

        inline int wrap_coordinate(int coordinate, int extent, bool periodic)
        {
            if (extent <= 0)
                return coordinate;
            if (periodic)
            {
                const int wrapped = coordinate % extent;
                return wrapped < 0 ? wrapped + extent : wrapped;
            }
            return coordinate;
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
        static constexpr int kMaxDim = 3;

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

        /// Restrict the fine interface into the coarse interface cells and
        /// prolongate the coarse state back into the fine interface cells.
        void synchronize()
        {
            if (interface_empty_)
                return;
            run_restriction();
            run_prolongation(core::real_t(1), /*use_snapshot=*/false);
            apply_flux_correction();
        }

        /// Snapshot the coarse stencil cells before the coarse level advances
        /// so the fine substeps can interpolate between the old and new state.
        void begin_coarse_step()
        {
            if (interface_empty_)
                return;
            for (std::size_t block_position = 0; block_position < global_blocks_.size();
                 ++block_position)
            {
                const int engine_index = local_engine_index(block_position);
                if (engine_index < 0 || global_blocks_[block_position].level != 0)
                    continue;
                auto &block = coarse_engine_->block(engine_index);
                view_t view = block.current_view();
                std::vector<core::real_t> &snapshot = coarse_snapshot_[block_position];
                const auto &nodes = snapshot_nodes_[block_position];
                for (std::size_t slot = 0; slot < nodes.size(); ++slot)
                {
                    core::real_t values[kMaxNodeComponents];
                    load_quantities(view, nodes[slot], values);
                    for (core::Index component = 0; component < kBlockComponents; ++component)
                        snapshot[slot * kBlockComponents + component] = values[component];
                }
            }
            snapshot_valid_ = true;
            compute_global_total(step_total_before_);
            step_total_valid_ = true;
        }

        /// Prolongate the linearly interpolated coarse state at the given fine
        /// substep boundary (alpha = substep / substeps) into the fine
        /// interface cells.  Does not restrict.
        void interpolate_fine(int substep, int substeps)
        {
            if (interface_empty_ || substeps <= 0)
                return;
            const core::real_t alpha =
                static_cast<core::real_t>(substep) / static_cast<core::real_t>(substeps);
            run_prolongation(alpha, snapshot_valid_);
        }

        std::size_t global_block_count() const
        {
            return global_blocks_.size();
        }
        std::size_t pair_count() const
        {
            return pairs_.size();
        }
        /// Payload bytes this rank packs and unpacks per sync, summed over the
        /// interface messages it participates in.  Proportional to the
        /// interface area, independent of the interior volume.
        std::size_t interface_payload_bytes() const
        {
            return interface_payload_bytes_;
        }
        /// Number of interface entries (coarse cells restricted and fine
        /// targets prolonged) this rank participates in.
        std::size_t interface_entry_count() const
        {
            return interface_entry_count_;
        }
        bool interface_empty() const
        {
            return interface_empty_;
        }

      private:
        static constexpr int kMaxNodeComponents = kMaxDim + 1 + kMaxDim * (kMaxDim + 1) / 2;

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
            domain::BlockDomain domain;
            std::vector<std::uint8_t> solid;
        };

        struct GlobalBlock
        {
            int level = 0;
            core::Index block_id = 0;
            int owner_rank = 0;
            int engine_index = 0;
            domain::BlockDomain domain;
            std::vector<std::uint8_t> solid;
        };

        struct LocalEntry
        {
            int level = 0;
            int engine_index = 0;
            std::size_t block_position = 0;
        };

        struct BlockPair
        {
            std::size_t coarse = 0;
            std::size_t fine = 0;
        };

        struct CellRef
        {
            std::size_t block = 0;
            core::Index node = 0;
        };

        struct RestrictEntry
        {
            int source_rank = 0;
            int destination_rank = 0;
            std::size_t source_block = 0;
            core::Index source_node = 0;
            std::size_t destination_block = 0;
            std::size_t destination_target = 0;
        };

        struct ProlongEntry
        {
            int source_rank = 0;
            int destination_rank = 0;
            std::size_t source_block = 0;
            core::Index source_node = 0;
            std::size_t destination_block = 0;
            std::size_t destination_target = 0;
            std::size_t snapshot_slot = 0;
            core::real_t weight = 0;
        };

        struct MessagePlan
        {
            int source_rank = 0;
            int destination_rank = 0;
            std::size_t begin = 0;
            std::size_t count = 0;
            int tag = 0;
            std::vector<core::real_t> send_buf;
            std::vector<core::real_t> recv_buf;
        };

        // ── Metadata exchange (once at construction) ──────────────────────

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

        std::vector<ParsedBlock> parse_frames(const std::vector<char> &gathered) const
        {
            std::vector<ParsedBlock> parsed;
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
                    parsed.push_back(std::move(block));
                }
                ASSERT_ENSURE(cursor == frame_end, ConfigValidationFailed,
                              "MomentLevelSynchronizer", "metadata frame has trailing bytes");
                cursor = frame_end;
                ++frame_rank;
            }
            return parsed;
        }

        // ── Geometry helpers ──────────────────────────────────────────────

        static std::array<int, 3> inner_size(const domain::BlockDomain &domain)
        {
            return {static_cast<int>(domain.inner_x_end() - domain.inner_x_begin()),
                    static_cast<int>(domain.inner_y_end() - domain.inner_y_begin()),
                    static_cast<int>(domain.inner_z_end() - domain.inner_z_begin())};
        }

        static std::array<int, 3> memory_origin(const domain::BlockDomain &domain)
        {
            return {static_cast<int>(domain.off_x()) - domain.halo_x(),
                    static_cast<int>(domain.off_y()) - domain.halo_y(),
                    static_cast<int>(domain.off_z()) - domain.halo_z()};
        }

        static std::array<int, 3> inner_origin(const domain::BlockDomain &domain)
        {
            return {static_cast<int>(domain.off_x()), static_cast<int>(domain.off_y()),
                    static_cast<int>(domain.off_z())};
        }

        bool block_solid(std::size_t block_position, core::Index node) const
        {
            const auto &solid = global_blocks_[block_position].solid;
            return !solid.empty() && node < solid.size() && solid[node] != 0;
        }

        std::array<int, 3> wrap_cell(int axis, int coordinate, int extent, bool periodic) const
        {
            return {axis == 0 ? level_transfer_detail::wrap_coordinate(coordinate, extent, periodic)
                              : 0,
                    axis == 1 ? level_transfer_detail::wrap_coordinate(coordinate, extent, periodic)
                              : 0,
                    axis == 2 ? level_transfer_detail::wrap_coordinate(coordinate, extent, periodic)
                              : 0};
        }

        void add_cell(std::unordered_map<level_transfer_detail::CoordKey, CellRef,
                                         level_transfer_detail::CoordHash> &map,
                      int x, int y, int z, std::size_t block, core::Index node,
                      bool overwrite) const
        {
            const level_transfer_detail::CoordKey key{x, y, z};
            if (!overwrite && map.find(key) != map.end())
                return;
            map[key] = CellRef{block, node};
        }

        int local_engine_index(std::size_t block_position) const
        {
            for (const LocalEntry &entry : local_entries_)
                if (entry.block_position == block_position)
                    return entry.engine_index;
            return -1;
        }

        int current_rank() const
        {
            if (collective_ && communication::MpiGuard::instance().enabled())
                return communication::MpiGuard::instance().rank();
            return 0;
        }

        // ── Layout construction ───────────────────────────────────────────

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

            std::vector<ParsedBlock> parsed = parse_frames(gathered);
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

            const int rank = current_rank();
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
                entry.domain = block.domain;
                entry.solid = block.solid;
                global_blocks_.push_back(std::move(entry));
                if (block.owner_rank == rank)
                    local_entries_.push_back(
                        LocalEntry{block.level, block.engine_index, block_position});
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

            // Block-pair count kept for diagnostics and tests that assert the
            // overlapping coarse/fine block topology.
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

            build_interface_plan();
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

        using CellMap = std::unordered_map<level_transfer_detail::CoordKey, CellRef,
                                           level_transfer_detail::CoordHash>;

        void build_interface_plan()
        {
            const int rank = current_rank();

            // Global extents and periodicity per axis.
            std::array<int, 3> coarse_dims{0, 0, 0};
            std::array<bool, 3> periodic{false, false, false};
            for (const GlobalBlock &block : global_blocks_)
            {
                if (block.level != 0)
                    continue;
                const auto size = inner_size(block.domain);
                const auto origin = inner_origin(block.domain);
                for (int axis = 0; axis < 3; ++axis)
                    coarse_dims[axis] = std::max(coarse_dims[axis], origin[axis] + size[axis]);
                periodic[0] = periodic[0] || block.domain.per_x();
                periodic[1] = periodic[1] || block.domain.per_y();
                periodic[2] = periodic[2] || block.domain.per_z();
            }
            for (int axis = 0; axis < 3; ++axis)
            {
                if (axis >= dim)
                {
                    coarse_dims[axis] = std::max(coarse_dims[axis], 1);
                    periodic[axis] = false;
                }
            }
            std::array<int, 3> fine_dims = coarse_dims;
            for (int axis = 0; axis < dim; ++axis)
            {
                if (coarse_dims[axis] > 1)
                    fine_dims[axis] = coarse_dims[axis] * 2;
            }
            global_periodic_ = periodic;
            coarse_dims_ = coarse_dims;
            fine_dims_ = fine_dims;

            // Maps of owned inner cells and fine memory cells.
            CellMap coarse_inner;
            CellMap fine_inner;
            CellMap fine_memory;
            for (std::size_t block_position = 0; block_position < global_blocks_.size();
                 ++block_position)
            {
                const GlobalBlock &block = global_blocks_[block_position];
                const domain::BlockDomain &domain = block.domain;
                const auto origin = memory_origin(domain);
                const int nx = static_cast<int>(domain.nx());
                const int ny = static_cast<int>(domain.ny());
                const int nz = static_cast<int>(domain.nz());
                const core::Index total = domain.total_nodes();
                for (core::Index node = 0; node < total; ++node)
                {
                    const int lx = static_cast<int>(node % static_cast<core::Index>(nx));
                    const int ly = static_cast<int>((node / static_cast<core::Index>(nx)) %
                                                    static_cast<core::Index>(ny));
                    const int lz = static_cast<int>(
                        node / (static_cast<core::Index>(nx) * static_cast<core::Index>(ny)));
                    const int global_x = origin[0] + lx;
                    const int global_y = origin[1] + ly;
                    const int global_z = origin[2] + lz;
                    const bool inner = lx >= static_cast<int>(domain.inner_x_begin()) &&
                                       lx < static_cast<int>(domain.inner_x_end()) &&
                                       ly >= static_cast<int>(domain.inner_y_begin()) &&
                                       ly < static_cast<int>(domain.inner_y_end()) &&
                                       lz >= static_cast<int>(domain.inner_z_begin()) &&
                                       lz < static_cast<int>(domain.inner_z_end());
                    if (block.level == 0)
                    {
                        if (inner)
                            add_cell(coarse_inner, global_x, global_y, global_z, block_position,
                                     node, true);
                    }
                    else
                    {
                        if (inner)
                        {
                            add_cell(fine_inner, global_x, global_y, global_z, block_position, node,
                                     true);
                            add_cell(fine_memory, global_x, global_y, global_z, block_position,
                                     node, true);
                        }
                        else
                        {
                            // Halo cells only fill a global coordinate when no
                            // fine block owns it as an inner cell.
                            add_cell(fine_memory, global_x, global_y, global_z, block_position,
                                     node, false);
                        }
                    }
                }
            }

            auto wrap_key = [&](std::array<int, 3> c,
                                const std::array<int, 3> &dims) -> std::array<int, 3>
            {
                for (int axis = 0; axis < 3; ++axis)
                    c[axis] = level_transfer_detail::wrap_coordinate(c[axis], dims[axis],
                                                                     global_periodic_[axis]);
                return c;
            };
            auto key_of = [](const std::array<int, 3> &c)
            { return level_transfer_detail::CoordKey{c[0], c[1], c[2]}; };

            // Covered coarse cells: every fine child exists in the fine inner
            // region.  The fine region is aligned to coarse cells.
            CellMap covered;
            for (const auto &[coord, ref] : coarse_inner)
            {
                (void)ref;
                int child_count = 1;
                for (int axis = 0; axis < dim; ++axis)
                    child_count *= 2;
                bool all_present = true;
                for (int code = 0; code < child_count; ++code)
                {
                    int remaining = code;
                    std::array<int, 3> child{coord.x, coord.y, coord.z};
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        const int side = remaining % 2;
                        remaining /= 2;
                        child[axis] = 2 * child[axis] + side;
                    }
                    child = wrap_key(child, fine_dims_);
                    if (fine_inner.find(key_of(child)) == fine_inner.end())
                    {
                        all_present = false;
                        break;
                    }
                }
                if (all_present)
                    covered[coord] = CellRef{0, 0};
            }

            // Interface coarse cells: covered cells adjacent to a coarse-only
            // cell inside the domain.
            std::vector<level_transfer_detail::CoordKey> interface_cells;
            for (const auto &[coord, ref] : covered)
            {
                (void)ref;
                int stencil_count = 1;
                for (int axis = 0; axis < dim; ++axis)
                    stencil_count *= 3;
                bool on_interface = false;
                for (int code = 0; code < stencil_count && !on_interface; ++code)
                {
                    int remaining = code;
                    std::array<int, 3> offset{0, 0, 0};
                    bool all_zero = true;
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        const int step = remaining % 3 - 1;
                        remaining /= 3;
                        offset[axis] = step;
                        if (step != 0)
                            all_zero = false;
                    }
                    if (all_zero)
                        continue;
                    std::array<int, 3> neighbor{coord.x + offset[0], coord.y + offset[1],
                                                coord.z + offset[2]};
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        if (global_periodic_[axis])
                        {
                            neighbor[axis] = level_transfer_detail::wrap_coordinate(
                                neighbor[axis], coarse_dims_[axis], true);
                        }
                        else if (neighbor[axis] < 0 || neighbor[axis] >= coarse_dims_[axis])
                        {
                            // Outside the physical domain: not a coarse-only
                            // neighbour.
                            neighbor = std::array<int, 3>{-1, -1, -1};
                            break;
                        }
                    }
                    if (neighbor[0] < 0)
                        continue;
                    if (covered.find(key_of(neighbor)) == covered.end() &&
                        coarse_inner.find(key_of(neighbor)) != coarse_inner.end())
                        on_interface = true;
                }
                if (on_interface)
                    interface_cells.push_back(coord);
            }
            std::sort(
                interface_cells.begin(), interface_cells.end(),
                [](const level_transfer_detail::CoordKey &left,
                   const level_transfer_detail::CoordKey &right)
                { return std::tie(left.x, left.y, left.z) < std::tie(right.x, right.y, right.z); });

            // Coarse-only boundary cells receive the global mass/momentum flux
            // correction; covered coarse cells are tracked so their volume can
            // be excluded from the global total.
            coarse_covered_nodes_.assign(global_blocks_.size(), {});
            coarse_only_boundary_nodes_.assign(global_blocks_.size(), {});
            for (std::size_t block_position = 0; block_position < global_blocks_.size();
                 ++block_position)
            {
                const GlobalBlock &block = global_blocks_[block_position];
                if (block.level != 0 || block.owner_rank != rank)
                    continue;
                const domain::BlockDomain &domain = block.domain;
                const auto origin = memory_origin(domain);
                const int nx = static_cast<int>(domain.nx());
                const int ny = static_cast<int>(domain.ny());
                for (core::Index node = 0; node < domain.total_nodes(); ++node)
                {
                    const int lx = static_cast<int>(node % static_cast<core::Index>(nx));
                    const int ly = static_cast<int>((node / static_cast<core::Index>(nx)) %
                                                    static_cast<core::Index>(ny));
                    const int lz = static_cast<int>(
                        node / (static_cast<core::Index>(nx) * static_cast<core::Index>(ny)));
                    if (lx < static_cast<int>(domain.inner_x_begin()) ||
                        lx >= static_cast<int>(domain.inner_x_end()) ||
                        ly < static_cast<int>(domain.inner_y_begin()) ||
                        ly >= static_cast<int>(domain.inner_y_end()) ||
                        lz < static_cast<int>(domain.inner_z_begin()) ||
                        lz >= static_cast<int>(domain.inner_z_end()))
                        continue;
                    const level_transfer_detail::CoordKey key{origin[0] + lx, origin[1] + ly,
                                                              origin[2] + lz};
                    if (covered.find(key) != covered.end())
                    {
                        coarse_covered_nodes_[block_position].push_back(node);
                        continue;
                    }
                    bool adjacent = false;
                    int stencil_count = 1;
                    for (int axis = 0; axis < dim; ++axis)
                        stencil_count *= 3;
                    for (int code = 0; code < stencil_count && !adjacent; ++code)
                    {
                        int remaining = code;
                        std::array<int, 3> offset{0, 0, 0};
                        bool all_zero = true;
                        for (int axis = 0; axis < dim; ++axis)
                        {
                            const int step = remaining % 3 - 1;
                            remaining /= 3;
                            offset[axis] = step;
                            if (step != 0)
                                all_zero = false;
                        }
                        if (all_zero)
                            continue;
                        std::array<int, 3> neighbor{key.x + offset[0], key.y + offset[1],
                                                    key.z + offset[2]};
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            if (global_periodic_[axis])
                                neighbor[axis] = level_transfer_detail::wrap_coordinate(
                                    neighbor[axis], coarse_dims_[axis], true);
                            else if (neighbor[axis] < 0 || neighbor[axis] >= coarse_dims_[axis])
                            {
                                neighbor = std::array<int, 3>{-1, -1, -1};
                                break;
                            }
                        }
                        if (neighbor[0] < 0)
                            continue;
                        if (covered.find(key_of(neighbor)) != covered.end())
                            adjacent = true;
                    }
                    if (adjacent)
                        coarse_only_boundary_nodes_[block_position].push_back(node);
                }
            }
            for (const auto &nodes : coarse_only_boundary_nodes_)
                local_boundary_count_ += static_cast<double>(nodes.size());
            global_boundary_count_ = collective_ ? communication::global_sum(local_boundary_count_)
                                                 : local_boundary_count_;

            // Per-block target lists and maps (only local blocks need the node
            // lists at run time; the index mapping stays global so entry
            // indices agree across ranks).
            snapshot_nodes_.assign(global_blocks_.size(), {});
            prolong_target_nodes_.assign(global_blocks_.size(), {});
            restrict_target_nodes_.assign(global_blocks_.size(), {});
            restrict_target_counts_.assign(global_blocks_.size(), {});
            std::vector<std::unordered_map<core::Index, std::size_t>> prolong_target_index(
                global_blocks_.size());
            std::vector<std::unordered_map<core::Index, std::size_t>> restrict_target_index(
                global_blocks_.size());

            auto ensure_restrict_target = [&](std::size_t block, core::Index node) -> std::size_t
            {
                auto &map = restrict_target_index[block];
                auto it = map.find(node);
                if (it != map.end())
                    return it->second;
                const std::size_t index = restrict_target_counts_[block].size();
                map.emplace(node, index);
                restrict_target_counts_[block].push_back(0);
                if (global_blocks_[block].owner_rank == rank)
                    restrict_target_nodes_[block].push_back(node);
                return index;
            };
            auto ensure_prolong_target = [&](std::size_t block, core::Index node) -> std::size_t
            {
                auto &map = prolong_target_index[block];
                auto it = map.find(node);
                if (it != map.end())
                    return it->second;
                const std::size_t index = map.size();
                map.emplace(node, index);
                if (global_blocks_[block].owner_rank == rank)
                    prolong_target_nodes_[block].push_back(node);
                return index;
            };

            // Restriction entries: fine children of every interface coarse cell.
            for (const auto &coord : interface_cells)
            {
                const CellRef coarse_ref = coarse_inner.at(coord);
                if (block_solid(coarse_ref.block, coarse_ref.node))
                    continue;
                int child_count = 1;
                for (int axis = 0; axis < dim; ++axis)
                    child_count *= 2;
                std::vector<std::pair<CellRef, core::Index>> children;
                for (int code = 0; code < child_count; ++code)
                {
                    int remaining = code;
                    std::array<int, 3> child{coord.x, coord.y, coord.z};
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        const int side = remaining % 2;
                        remaining /= 2;
                        child[axis] = 2 * child[axis] + side;
                    }
                    child = wrap_key(child, fine_dims_);
                    auto it = fine_inner.find(key_of(child));
                    if (it == fine_inner.end())
                        continue;
                    if (block_solid(it->second.block, it->second.node))
                        continue;
                    children.emplace_back(it->second, static_cast<core::Index>(0));
                }
                if (children.empty())
                    continue;
                const std::size_t destination_target =
                    ensure_restrict_target(coarse_ref.block, coarse_ref.node);
                restrict_target_counts_[coarse_ref.block][destination_target] +=
                    static_cast<std::uint32_t>(children.size());
                for (const auto &[fine_ref, unused] : children)
                {
                    (void)unused;
                    RestrictEntry entry;
                    entry.source_rank = global_blocks_[fine_ref.block].owner_rank;
                    entry.destination_rank = global_blocks_[coarse_ref.block].owner_rank;
                    entry.source_block = fine_ref.block;
                    entry.source_node = fine_ref.node;
                    entry.destination_block = coarse_ref.block;
                    entry.destination_target = destination_target;
                    restrict_entries_.push_back(entry);
                }
            }

            // Prolongation targets: children of interface coarse cells plus
            // fine halo cells whose parent coarse cell is coarse-only.
            std::map<std::pair<std::size_t, core::Index>, std::size_t> target_slot;
            auto add_prolong_target = [&](std::size_t fine_block, core::Index fine_node)
            {
                if (block_solid(fine_block, fine_node))
                    return;
                const auto key = std::make_pair(fine_block, fine_node);
                if (target_slot.find(key) != target_slot.end())
                    return;
                const std::size_t target = ensure_prolong_target(fine_block, fine_node);
                target_slot.emplace(key, target);
            };
            for (const auto &coord : interface_cells)
            {
                int child_count = 1;
                for (int axis = 0; axis < dim; ++axis)
                    child_count *= 2;
                for (int code = 0; code < child_count; ++code)
                {
                    int remaining = code;
                    std::array<int, 3> child{coord.x, coord.y, coord.z};
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        const int side = remaining % 2;
                        remaining /= 2;
                        child[axis] = 2 * child[axis] + side;
                    }
                    child = wrap_key(child, fine_dims_);
                    auto it = fine_inner.find(key_of(child));
                    if (it != fine_inner.end())
                        add_prolong_target(it->second.block, it->second.node);
                }
            }
            for (std::size_t block_position = 0; block_position < global_blocks_.size();
                 ++block_position)
            {
                const GlobalBlock &block = global_blocks_[block_position];
                if (block.level != 1)
                    continue;
                const domain::BlockDomain &domain = block.domain;
                const auto origin = memory_origin(domain);
                const int nx = static_cast<int>(domain.nx());
                const int ny = static_cast<int>(domain.ny());
                const int nz = static_cast<int>(domain.nz());
                for (core::Index node = 0; node < domain.total_nodes(); ++node)
                {
                    const int lx = static_cast<int>(node % static_cast<core::Index>(nx));
                    const int ly = static_cast<int>((node / static_cast<core::Index>(nx)) %
                                                    static_cast<core::Index>(ny));
                    const int lz = static_cast<int>(
                        node / (static_cast<core::Index>(nx) * static_cast<core::Index>(ny)));
                    const bool inner = lx >= static_cast<int>(domain.inner_x_begin()) &&
                                       lx < static_cast<int>(domain.inner_x_end()) &&
                                       ly >= static_cast<int>(domain.inner_y_begin()) &&
                                       ly < static_cast<int>(domain.inner_y_end()) &&
                                       lz >= static_cast<int>(domain.inner_z_begin()) &&
                                       lz < static_cast<int>(domain.inner_z_end());
                    if (inner)
                        continue;
                    std::array<int, 3> fine_global{origin[0] + lx, origin[1] + ly, origin[2] + lz};
                    fine_global = wrap_key(fine_global, fine_dims_);
                    std::array<int, 3> parent{0, 0, 0};
                    for (int axis = 0; axis < 3; ++axis)
                        parent[axis] = axis < dim
                                           ? level_transfer_detail::floor_half(fine_global[axis])
                                           : fine_global[axis];
                    auto coarse_it = coarse_inner.find(key_of(parent));
                    if (coarse_it == coarse_inner.end())
                        continue;
                    if (covered.find(key_of(parent)) != covered.end())
                        continue;
                    add_prolong_target(block_position, node);
                }
            }

            // Prolongation stencil entries for every target.
            for (const auto &[key, target] : target_slot)
            {
                const std::size_t fine_block = key.first;
                const core::Index fine_node = key.second;
                const GlobalBlock &block = global_blocks_[fine_block];
                const domain::BlockDomain &domain = block.domain;
                const auto origin = memory_origin(domain);
                const int nx = static_cast<int>(domain.nx());
                const int ny = static_cast<int>(domain.ny());
                const int lx = static_cast<int>(fine_node % static_cast<core::Index>(nx));
                const int ly = static_cast<int>((fine_node / static_cast<core::Index>(nx)) %
                                                static_cast<core::Index>(ny));
                const int lz = static_cast<int>(
                    fine_node / (static_cast<core::Index>(nx) * static_cast<core::Index>(ny)));
                std::array<int, 3> fine_global{origin[0] + lx, origin[1] + ly, origin[2] + lz};
                fine_global = wrap_key(fine_global, fine_dims_);
                std::array<int, 3> parent{0, 0, 0};
                for (int axis = 0; axis < 3; ++axis)
                    parent[axis] = axis < dim ? level_transfer_detail::floor_half(fine_global[axis])
                                              : fine_global[axis];
                auto center_it = coarse_inner.find(key_of(parent));
                if (center_it == coarse_inner.end())
                    continue;
                if (block_solid(center_it->second.block, center_it->second.node))
                    continue;
                std::array<int, 3> side{0, 0, 0};
                for (int axis = 0; axis < dim; ++axis)
                    side[axis] = fine_global[axis] - 2 * parent[axis];

                core::real_t center_weight = core::real_t(1);
                std::vector<std::pair<CellRef, core::real_t>> terms;
                int stencil_count = 1;
                for (int axis = 0; axis < dim; ++axis)
                    stencil_count *= 3;
                for (int code = 0; code < stencil_count; ++code)
                {
                    int remaining = code;
                    std::array<int, 3> offset{0, 0, 0};
                    core::real_t weight = core::real_t(1);
                    bool all_zero = true;
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        const int step = remaining % 3 - 1;
                        remaining /= 3;
                        offset[axis] = step;
                        if (step != 0)
                            all_zero = false;
                        weight *= level_transfer_detail::axis_offset_weight(side[axis], step);
                    }
                    if (all_zero)
                        continue;
                    std::array<int, 3> neighbor{parent[0] + offset[0], parent[1] + offset[1],
                                                parent[2] + offset[2]};
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        if (global_periodic_[axis])
                            neighbor[axis] = level_transfer_detail::wrap_coordinate(
                                neighbor[axis], coarse_dims_[axis], true);
                        else if (neighbor[axis] < 0 || neighbor[axis] >= coarse_dims_[axis])
                        {
                            neighbor = std::array<int, 3>{-1, -1, -1};
                            break;
                        }
                    }
                    if (neighbor[0] < 0)
                        continue;
                    auto it = coarse_inner.find(key_of(neighbor));
                    if (it == coarse_inner.end())
                        continue;
                    if (block_solid(it->second.block, it->second.node))
                        continue;
                    terms.emplace_back(it->second, weight);
                    center_weight -= weight;
                }
                if (std::abs(static_cast<double>(center_weight)) > 1e-15)
                    terms.emplace_back(center_it->second, center_weight);
                for (const auto &[coarse_ref, weight] : terms)
                {
                    ProlongEntry entry;
                    entry.source_rank = global_blocks_[coarse_ref.block].owner_rank;
                    entry.destination_rank = block.owner_rank;
                    entry.source_block = coarse_ref.block;
                    entry.source_node = coarse_ref.node;
                    entry.destination_block = fine_block;
                    entry.destination_target = target;
                    entry.weight = weight;
                    prolong_entries_.push_back(entry);
                }
            }

            // Deterministic ordering shared by every rank.
            std::sort(restrict_entries_.begin(), restrict_entries_.end(),
                      [](const RestrictEntry &left, const RestrictEntry &right)
                      {
                          return std::tie(left.source_rank, left.destination_rank,
                                          left.source_block, left.source_node,
                                          left.destination_block, left.destination_target) <
                                 std::tie(right.source_rank, right.destination_rank,
                                          right.source_block, right.source_node,
                                          right.destination_block, right.destination_target);
                      });
            std::sort(
                prolong_entries_.begin(), prolong_entries_.end(),
                [](const ProlongEntry &left, const ProlongEntry &right)
                {
                    return std::tie(left.source_rank, left.destination_rank, left.source_block,
                                    left.source_node, left.destination_block,
                                    left.destination_target, left.weight) <
                           std::tie(right.source_rank, right.destination_rank, right.source_block,
                                    right.source_node, right.destination_block,
                                    right.destination_target, right.weight);
                });

            // Snapshot slots: unique coarse stencil nodes per coarse block.
            for (std::size_t block_position = 0; block_position < global_blocks_.size();
                 ++block_position)
            {
                if (global_blocks_[block_position].level != 0)
                    continue;
                std::vector<core::Index> nodes;
                for (const ProlongEntry &entry : prolong_entries_)
                    if (entry.source_block == block_position)
                        nodes.push_back(entry.source_node);
                std::sort(nodes.begin(), nodes.end());
                nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
                snapshot_nodes_[block_position] = std::move(nodes);
            }
            for (ProlongEntry &entry : prolong_entries_)
            {
                const auto &nodes = snapshot_nodes_[entry.source_block];
                const auto it = std::lower_bound(nodes.begin(), nodes.end(), entry.source_node);
                entry.snapshot_slot = static_cast<std::size_t>(it - nodes.begin());
            }

            // Allocate per-rank working buffers only for local interface blocks.
            coarse_snapshot_.resize(global_blocks_.size());
            restrict_acc_.resize(global_blocks_.size());
            prolong_acc_.resize(global_blocks_.size());
            for (std::size_t block_position = 0; block_position < global_blocks_.size();
                 ++block_position)
            {
                if (global_blocks_[block_position].owner_rank != rank)
                    continue;
                if (global_blocks_[block_position].level == 0)
                {
                    coarse_snapshot_[block_position].assign(
                        snapshot_nodes_[block_position].size() * kBlockComponents, core::real_t(0));
                    restrict_acc_[block_position].assign(
                        restrict_target_counts_[block_position].size() * kBlockComponents,
                        core::real_t(0));
                }
                else
                {
                    prolong_acc_[block_position].assign(
                        prolong_target_nodes_[block_position].size() * kBlockComponents,
                        core::real_t(0));
                }
            }

            build_messages(restrict_entries_, restrict_messages_, 1);
            build_messages(prolong_entries_, prolong_messages_, 1000);

            // Per-rank interface payload bytes (send + receive entries).
            interface_payload_bytes_ = 0;
            interface_entry_count_ = 0;
            for (const auto &entry : restrict_entries_)
            {
                if (entry.source_rank == rank || entry.destination_rank == rank)
                {
                    interface_payload_bytes_ +=
                        static_cast<std::size_t>(kBlockComponents) * sizeof(core::real_t);
                    ++interface_entry_count_;
                }
            }
            for (const auto &entry : prolong_entries_)
            {
                if (entry.source_rank == rank || entry.destination_rank == rank)
                {
                    interface_payload_bytes_ +=
                        static_cast<std::size_t>(kBlockComponents) * sizeof(core::real_t);
                    ++interface_entry_count_;
                }
            }
            interface_empty_ = restrict_entries_.empty() && prolong_entries_.empty();

            if (collective_ && communication::MpiGuard::instance().enabled() && !interface_empty_)
            {
                std::vector<communication::MpiBlockInfo> infos;
                infos.reserve(global_blocks_.size());
                for (const GlobalBlock &block : global_blocks_)
                {
                    communication::MpiBlockInfo info;
                    info.block = block.domain;
                    info.owner_rank = block.owner_rank;
                    infos.push_back(info);
                }
                transport_ = communication::create_transport(infos);
            }
        }

        template <class Entry>
        void build_messages(const std::vector<Entry> &entries, std::vector<MessagePlan> &messages,
                            int tag_base)
        {
            messages.clear();
            std::size_t index = 0;
            int tag = tag_base;
            while (index < entries.size())
            {
                const int source_rank = entries[index].source_rank;
                const int destination_rank = entries[index].destination_rank;
                std::size_t end = index + 1;
                while (end < entries.size() && entries[end].source_rank == source_rank &&
                       entries[end].destination_rank == destination_rank)
                    ++end;
                MessagePlan plan;
                plan.source_rank = source_rank;
                plan.destination_rank = destination_rank;
                plan.begin = index;
                plan.count = end - index;
                plan.tag = tag++;
                messages.push_back(std::move(plan));
                index = end;
            }
        }

        // ── Transfer helpers ──────────────────────────────────────────────

        void load_quantities(const view_t &view, core::Index node, core::real_t *out) const
        {
            const core::real_t rho = view.rho(node);
            out[0] = rho;
            for (int axis = 0; axis < dim; ++axis)
                out[1 + axis] = rho * view.u(node, axis);
            for (int component = 0; component < n_pi; ++component)
                out[1 + dim + component] = view.pi(node, component);
        }

        void store_quantities(view_t &view, core::Index node, const core::real_t *in,
                              core::real_t pi_scale) const
        {
            const core::real_t rho = in[0];
            view.set_rho(node, rho);
            const core::real_t inv_rho =
                rho > core::real_t(0) ? core::real_t(1) / rho : core::real_t(0);
            for (int axis = 0; axis < dim; ++axis)
                view.set_u(node, axis, in[1 + axis] * inv_rho);
            for (int component = 0; component < n_pi; ++component)
                view.set_pi(node, component, in[1 + dim + component] * pi_scale);
        }

        block_t &block_for(std::size_t block_position)
        {
            for (const LocalEntry &entry : local_entries_)
            {
                if (entry.block_position != block_position)
                    continue;
                return entry.level == 0 ? coarse_engine_->block(entry.engine_index)
                                        : fine_engine_->block(entry.engine_index);
            }
            throw std::logic_error("MomentLevelSynchronizer: block is not local");
        }

        /// Global conserved totals in fine-cell volume units: coarse-only
        /// cells carry 2^dim fine volumes, fine cells carry one.
        void compute_global_total(core::real_t *out)
        {
            for (int component = 0; component < 1 + dim; ++component)
                out[component] = core::real_t(0);
            const core::real_t coarse_volume =
                static_cast<core::real_t>(1u << static_cast<unsigned>(dim));
            const int rank = current_rank();
            for (std::size_t block_position = 0; block_position < global_blocks_.size();
                 ++block_position)
            {
                const GlobalBlock &block = global_blocks_[block_position];
                if (block.owner_rank != rank)
                    continue;
                block_t &engine_block = block_for(block_position);
                view_t view = engine_block.current_view();
                if (block.level == 1)
                {
                    const domain::BlockDomain &domain = block.domain;
                    const int nx = static_cast<int>(domain.nx());
                    const int ny = static_cast<int>(domain.ny());
                    for (core::Index node = 0; node < domain.total_nodes(); ++node)
                    {
                        const int lx = static_cast<int>(node % static_cast<core::Index>(nx));
                        const int ly = static_cast<int>((node / static_cast<core::Index>(nx)) %
                                                        static_cast<core::Index>(ny));
                        const int lz = static_cast<int>(
                            node / (static_cast<core::Index>(nx) * static_cast<core::Index>(ny)));
                        if (lx < static_cast<int>(domain.inner_x_begin()) ||
                            lx >= static_cast<int>(domain.inner_x_end()) ||
                            ly < static_cast<int>(domain.inner_y_begin()) ||
                            ly >= static_cast<int>(domain.inner_y_end()) ||
                            lz < static_cast<int>(domain.inner_z_begin()) ||
                            lz >= static_cast<int>(domain.inner_z_end()))
                            continue;
                        const core::real_t rho = view.rho(node);
                        out[0] += rho;
                        for (int axis = 0; axis < dim; ++axis)
                            out[1 + axis] += rho * view.u(node, axis);
                    }
                }
                else
                {
                    const domain::BlockDomain &domain = block.domain;
                    const int nx = static_cast<int>(domain.nx());
                    const int ny = static_cast<int>(domain.ny());
                    for (core::Index node = 0; node < domain.total_nodes(); ++node)
                    {
                        const int lx = static_cast<int>(node % static_cast<core::Index>(nx));
                        const int ly = static_cast<int>((node / static_cast<core::Index>(nx)) %
                                                        static_cast<core::Index>(ny));
                        const int lz = static_cast<int>(
                            node / (static_cast<core::Index>(nx) * static_cast<core::Index>(ny)));
                        if (lx < static_cast<int>(domain.inner_x_begin()) ||
                            lx >= static_cast<int>(domain.inner_x_end()) ||
                            ly < static_cast<int>(domain.inner_y_begin()) ||
                            ly >= static_cast<int>(domain.inner_y_end()) ||
                            lz < static_cast<int>(domain.inner_z_begin()) ||
                            lz >= static_cast<int>(domain.inner_z_end()))
                            continue;
                        // Covered coarse cells are represented by the fine level.
                        const bool is_covered =
                            std::find(coarse_covered_nodes_[block_position].begin(),
                                      coarse_covered_nodes_[block_position].end(),
                                      node) != coarse_covered_nodes_[block_position].end();
                        if (is_covered)
                            continue;
                        const core::real_t rho = view.rho(node);
                        out[0] += rho * coarse_volume;
                        for (int axis = 0; axis < dim; ++axis)
                            out[1 + axis] += rho * view.u(node, axis) * coarse_volume;
                    }
                }
            }
        }

        void apply_flux_correction()
        {
            if (!step_total_valid_ || global_boundary_count_ <= 0.0)
            {
                step_total_valid_ = false;
                return;
            }
            core::real_t after[1 + kMaxDim] = {};
            compute_global_total(after);
            core::real_t delta[1 + kMaxDim] = {};
            for (int component = 0; component < 1 + dim; ++component)
            {
                const core::real_t local_delta = after[component] - step_total_before_[component];
                delta[component] =
                    collective_ ? communication::global_sum(local_delta) : local_delta;
            }
            const core::real_t coarse_volume =
                static_cast<core::real_t>(1u << static_cast<unsigned>(dim));
            const core::real_t scale =
                core::real_t(1) /
                (static_cast<core::real_t>(global_boundary_count_) * coarse_volume);
            const core::real_t drho = -delta[0] * scale;
            core::real_t dmom[kMaxDim] = {};
            for (int axis = 0; axis < dim; ++axis)
                dmom[axis] = -delta[1 + axis] * scale;

            for (std::size_t block_position = 0; block_position < global_blocks_.size();
                 ++block_position)
            {
                if (global_blocks_[block_position].level != 0)
                    continue;
                if (coarse_only_boundary_nodes_[block_position].empty())
                    continue;
                block_t &block = block_for(block_position);
                view_t view = block.current_view();
                for (const core::Index node : coarse_only_boundary_nodes_[block_position])
                {
                    const core::real_t rho = view.rho(node);
                    const core::real_t new_rho = rho + drho;
                    view.set_rho(node, new_rho);
                    if (new_rho > core::real_t(0))
                    {
                        for (int axis = 0; axis < dim; ++axis)
                        {
                            const core::real_t momentum = rho * view.u(node, axis) + dmom[axis];
                            view.set_u(node, axis, momentum / new_rho);
                        }
                    }
                }
            }
            step_total_valid_ = false;
        }

        void run_restriction()
        {
            const int rank = current_rank();
            if (restrict_messages_.empty())
                return;

            // Reset local accumulators.
            for (const LocalEntry &entry : local_entries_)
            {
                if (entry.level != 0)
                    continue;
                std::fill(restrict_acc_[entry.block_position].begin(),
                          restrict_acc_[entry.block_position].end(), core::real_t(0));
            }

            // Same-rank entries are accumulated directly.
            for (const RestrictEntry &entry : restrict_entries_)
            {
                if (entry.source_rank != rank || entry.destination_rank != rank)
                    continue;
                block_t &source_block = block_for(entry.source_block);
                view_t source_view = source_block.current_view();
                core::real_t values[kMaxNodeComponents];
                load_quantities(source_view, entry.source_node, values);
                auto &acc = restrict_acc_[entry.destination_block];
                const std::size_t base = entry.destination_target * kBlockComponents;
                for (core::Index component = 0; component < kBlockComponents; ++component)
                    acc[base + component] += values[component];
            }

            // Cross-rank messages.
            bool posted = false;
            if (transport_)
            {
                for (MessagePlan &message : restrict_messages_)
                {
                    if (message.source_rank == message.destination_rank)
                        continue;
                    const std::size_t words = message.count * kBlockComponents;
                    if (message.source_rank == rank)
                    {
                        message.send_buf.resize(words);
                        pack_restrict(message, message.send_buf.data());
                        transport_->isend(message.destination_rank, message.send_buf.data(),
                                          words * sizeof(core::real_t), message.tag);
                        posted = true;
                    }
                    if (message.destination_rank == rank)
                    {
                        message.recv_buf.resize(words);
                        transport_->irecv(message.source_rank, message.recv_buf.data(),
                                          words * sizeof(core::real_t), message.tag);
                        posted = true;
                    }
                }
                if (posted)
                    transport_->wait_all();
            }

            if (posted)
            {
                for (const MessagePlan &message : restrict_messages_)
                {
                    if (message.destination_rank != rank ||
                        message.source_rank == message.destination_rank)
                        continue;
                    const std::size_t words = message.count * kBlockComponents;
                    const core::real_t *buffer = message.recv_buf.data();
                    for (std::size_t offset = 0; offset < message.count; ++offset)
                    {
                        const RestrictEntry &entry = restrict_entries_[message.begin + offset];
                        auto &acc = restrict_acc_[entry.destination_block];
                        const std::size_t base = entry.destination_target * kBlockComponents;
                        const core::real_t *values = buffer + offset * kBlockComponents;
                        for (core::Index component = 0; component < kBlockComponents; ++component)
                            acc[base + component] += values[component];
                    }
                    (void)words;
                }
            }

            // Finalize coarse interface targets.
            for (const LocalEntry &entry : local_entries_)
            {
                if (entry.level != 0)
                    continue;
                const std::size_t block_position = entry.block_position;
                const auto &counts = restrict_target_counts_[block_position];
                if (counts.empty())
                    continue;
                block_t &block = block_for(block_position);
                view_t view = block.current_view();
                auto &acc = restrict_acc_[block_position];
                for (std::size_t target = 0; target < counts.size(); ++target)
                {
                    const std::uint32_t count = counts[target];
                    if (count == 0)
                        continue;
                    core::real_t values[kMaxNodeComponents];
                    const std::size_t base = target * kBlockComponents;
                    const core::real_t inv = core::real_t(1) / static_cast<core::real_t>(count);
                    for (core::Index component = 0; component < kBlockComponents; ++component)
                        values[component] = acc[base + component] * inv;
                    store_quantities(view, restrict_target_nodes_[block_position][target], values,
                                     operator_.restriction_scale());
                }
            }
        }

        void pack_restrict(const MessagePlan &message, core::real_t *out)
        {
            for (std::size_t offset = 0; offset < message.count; ++offset)
            {
                const RestrictEntry &entry = restrict_entries_[message.begin + offset];
                block_t &source_block = block_for(entry.source_block);
                view_t view = source_block.current_view();
                load_quantities(view, entry.source_node, out + offset * kBlockComponents);
            }
        }

        void run_prolongation(core::real_t alpha, bool use_snapshot)
        {
            const int rank = current_rank();
            if (prolong_messages_.empty())
                return;

            for (const LocalEntry &entry : local_entries_)
            {
                if (entry.level != 1)
                    continue;
                std::fill(prolong_acc_[entry.block_position].begin(),
                          prolong_acc_[entry.block_position].end(), core::real_t(0));
            }

            // Same-rank entries.
            for (const ProlongEntry &entry : prolong_entries_)
            {
                if (entry.source_rank != rank || entry.destination_rank != rank)
                    continue;
                block_t &source_block = block_for(entry.source_block);
                view_t source_view = source_block.current_view();
                core::real_t values[kMaxNodeComponents];
                load_quantities(source_view, entry.source_node, values);
                if (use_snapshot)
                {
                    const auto &snapshot = coarse_snapshot_[entry.source_block];
                    const std::size_t base = entry.snapshot_slot * kBlockComponents;
                    for (core::Index component = 0; component < kBlockComponents; ++component)
                        values[component] = (core::real_t(1) - alpha) * snapshot[base + component] +
                                            alpha * values[component];
                }
                auto &acc = prolong_acc_[entry.destination_block];
                const std::size_t base = entry.destination_target * kBlockComponents;
                for (core::Index component = 0; component < kBlockComponents; ++component)
                    acc[base + component] += entry.weight * values[component];
            }

            bool posted = false;
            if (transport_)
            {
                for (MessagePlan &message : prolong_messages_)
                {
                    if (message.source_rank == message.destination_rank)
                        continue;
                    const std::size_t words = message.count * kBlockComponents;
                    if (message.source_rank == rank)
                    {
                        message.send_buf.resize(words);
                        pack_prolong(message, message.send_buf.data(), alpha, use_snapshot);
                        transport_->isend(message.destination_rank, message.send_buf.data(),
                                          words * sizeof(core::real_t), message.tag);
                        posted = true;
                    }
                    if (message.destination_rank == rank)
                    {
                        message.recv_buf.resize(words);
                        transport_->irecv(message.source_rank, message.recv_buf.data(),
                                          words * sizeof(core::real_t), message.tag);
                        posted = true;
                    }
                }
                if (posted)
                    transport_->wait_all();
            }

            if (posted)
            {
                for (const MessagePlan &message : prolong_messages_)
                {
                    if (message.destination_rank != rank ||
                        message.source_rank == message.destination_rank)
                        continue;
                    const core::real_t *buffer = message.recv_buf.data();
                    for (std::size_t offset = 0; offset < message.count; ++offset)
                    {
                        const ProlongEntry &entry = prolong_entries_[message.begin + offset];
                        auto &acc = prolong_acc_[entry.destination_block];
                        const std::size_t base = entry.destination_target * kBlockComponents;
                        const core::real_t *values = buffer + offset * kBlockComponents;
                        for (core::Index component = 0; component < kBlockComponents; ++component)
                            acc[base + component] += entry.weight * values[component];
                    }
                }
            }

            for (const LocalEntry &entry : local_entries_)
            {
                if (entry.level != 1)
                    continue;
                const std::size_t block_position = entry.block_position;
                if (prolong_target_nodes_[block_position].empty())
                    continue;
                block_t &block = block_for(block_position);
                view_t view = block.current_view();
                auto &acc = prolong_acc_[block_position];
                for (std::size_t target = 0; target < prolong_target_nodes_[block_position].size();
                     ++target)
                {
                    const std::size_t base = target * kBlockComponents;
                    store_quantities(view, prolong_target_nodes_[block_position][target],
                                     acc.data() + base, operator_.prolongation_scale());
                }
            }
        }

        void pack_prolong(const MessagePlan &message, core::real_t *out, core::real_t alpha,
                          bool use_snapshot)
        {
            for (std::size_t offset = 0; offset < message.count; ++offset)
            {
                const ProlongEntry &entry = prolong_entries_[message.begin + offset];
                block_t &source_block = block_for(entry.source_block);
                view_t view = source_block.current_view();
                core::real_t *values = out + offset * kBlockComponents;
                load_quantities(view, entry.source_node, values);
                if (use_snapshot)
                {
                    const auto &snapshot = coarse_snapshot_[entry.source_block];
                    const std::size_t base = entry.snapshot_slot * kBlockComponents;
                    for (core::Index component = 0; component < kBlockComponents; ++component)
                        values[component] = (core::real_t(1) - alpha) * snapshot[base + component] +
                                            alpha * values[component];
                }
            }
        }

        Engine *coarse_engine_ = nullptr;
        Engine *fine_engine_ = nullptr;
        communication::ConservativeGridTransferOperator operator_;
        bool collective_ = true;

        std::vector<GlobalBlock> global_blocks_;
        std::vector<LocalEntry> local_entries_;
        std::vector<BlockPair> pairs_;
        std::vector<RestrictEntry> restrict_entries_;
        std::vector<ProlongEntry> prolong_entries_;
        std::vector<MessagePlan> restrict_messages_;
        std::vector<MessagePlan> prolong_messages_;
        std::vector<std::vector<core::Index>> coarse_covered_nodes_;
        std::vector<std::vector<core::Index>> coarse_only_boundary_nodes_;
        std::vector<std::vector<core::Index>> snapshot_nodes_;
        std::vector<std::vector<core::Index>> prolong_target_nodes_;
        std::vector<std::vector<core::Index>> restrict_target_nodes_;
        std::vector<std::vector<std::uint32_t>> restrict_target_counts_;
        std::vector<std::vector<core::real_t>> coarse_snapshot_;
        std::vector<std::vector<core::real_t>> restrict_acc_;
        std::vector<std::vector<core::real_t>> prolong_acc_;
        std::unique_ptr<communication::IHaloTransport> transport_;
        std::array<int, 3> coarse_dims_{0, 0, 0};
        std::array<int, 3> fine_dims_{0, 0, 0};
        std::array<bool, 3> global_periodic_{false, false, false};
        bool snapshot_valid_ = false;
        bool step_total_valid_ = false;
        core::real_t step_total_before_[1 + kMaxDim] = {};
        double local_boundary_count_ = 0.0;
        double global_boundary_count_ = 0.0;
        bool interface_empty_ = true;
        std::size_t interface_payload_bytes_ = 0;
        std::size_t interface_entry_count_ = 0;
    };
} // namespace opencal::pipeline
