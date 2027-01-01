#pragma once
// ============================================================================
//  octree_forest.hpp — 2:1-balanced Forest-of-Octrees with Morton SFC ordering
// ============================================================================
//
//  Provides O(1) hashed octree leaf lookup, arbitrary nesting depth, iterative
//  2:1 face-balance enforcement, dynamic regrid deltas, and Morton space-
//  filling-curve (SFC) weighted load balancing for multi-rank AMR migration.

#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/domain/block_id.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace opencal::domain
{
    inline constexpr int kMaxOctreeLevel = 10;

    /// Immutable address of one octant/quadrant inside a root-block forest.
    struct OctreeNodeKey
    {
        std::uint32_t root_index = 0;
        std::uint8_t level = 0;
        std::uint32_t x = 0;
        std::uint32_t y = 0;
        std::uint32_t z = 0;

        bool operator==(const OctreeNodeKey &other) const noexcept
        {
            return root_index == other.root_index && level == other.level && x == other.x &&
                   y == other.y && z == other.z;
        }

        bool operator!=(const OctreeNodeKey &other) const noexcept
        {
            return !(*this == other);
        }

        /// Interleaved 3D Morton code (up to 10 bits per axis inside the root
        /// block, prefixed by root_index in the upper bits for forest ordering).
        std::uint64_t morton_code() const noexcept;

        /// Parent key at level - 1. Callers must ensure level > 0.
        OctreeNodeKey parent() const noexcept;

        /// Child key at level + 1 for octant `child_index` in [0, 2^D).
        OctreeNodeKey child(int child_index, int dimension) const noexcept;
    };

    struct OctreeNodeKeyHash
    {
        std::size_t operator()(const OctreeNodeKey &key) const noexcept;
    };

    enum class OctreeNeighborKind : std::uint8_t
    {
        Boundary = 0,
        SameLevel = 1,
        FinerToCoarser = 2,
        CoarserToFiner = 3,
    };

    struct OctreeNeighborRelation
    {
        OctreeNeighborKind kind = OctreeNeighborKind::Boundary;
        std::vector<OctreeNodeKey> neighbors;
    };

    enum class RegridMarker : std::uint8_t
    {
        Keep = 0,
        Refine = 1,
        Coarsen = 2,
    };

    struct OctreeSplitEvent
    {
        OctreeNodeKey parent_key;
        BlockId parent_block;
        std::vector<OctreeNodeKey> child_keys;
        std::vector<BlockId> child_blocks;
    };

    struct OctreeMergeEvent
    {
        OctreeNodeKey parent_key;
        BlockId parent_block;
        std::vector<OctreeNodeKey> child_keys;
        std::vector<BlockId> child_blocks;
    };

    struct RegridPlan
    {
        std::vector<OctreeSplitEvent> splits;
        std::vector<OctreeMergeEvent> merges;
    };

    struct BlockMigration
    {
        BlockId block_id{};
        OctreeNodeKey key{};
        int source_rank = 0;
        int destination_rank = 0;
    };

    struct MigrationPlan
    {
        std::vector<BlockMigration> moves;
        std::vector<double> rank_loads;
        double imbalance_ratio = 0.0;
    };

    /// Dynamic, 2:1-balanced Forest-of-Octrees topology container.
    class OctreeForest
    {
      public:
        struct LeafEntry
        {
            BlockId block_id{};
            int rank = 0;
        };

        OctreeForest(int dimension, std::uint32_t root_nx, std::uint32_t root_ny,
                     std::uint32_t root_nz = 1, bool periodic_x = false, bool periodic_y = false,
                     bool periodic_z = false);

        int dimension() const noexcept
        {
            return dimension_;
        }
        std::size_t num_leaves() const noexcept
        {
            return leaves_.size();
        }
        int max_level() const noexcept;

        /// O(1) lookup by octree address.
        const LeafEntry *find(const OctreeNodeKey &key) const noexcept;
        LeafEntry *find(const OctreeNodeKey &key) noexcept;

        /// O(1) lookup by strong BlockId.
        const OctreeNodeKey *key_of(BlockId block_id) const noexcept;

        /// Sorted list of all active leaves ordered by Morton SFC code.
        std::vector<OctreeNodeKey> sfc_ordered_leaves() const;

        /// Resolve face-adjacent neighbor(s) in O(1) hash lookups.
        OctreeNeighborRelation resolve_face_neighbor(const OctreeNodeKey &key,
                                                     core::FaceDirection direction) const;

        /// Compute same-level neighbor address across root boundaries, or return
        /// false if outside a non-periodic domain face.
        bool same_level_neighbor_key(const OctreeNodeKey &key, core::FaceDirection direction,
                                     OctreeNodeKey &out_neighbor) const noexcept;

        /// Split one active leaf into 2^D children. Returns false if the key is
        /// not an active leaf or already at kMaxOctreeLevel.
        bool refine_leaf(const OctreeNodeKey &key);

        /// Merge all 2^D active sibling leaves back into their parent.
        bool coarsen_siblings(const OctreeNodeKey &parent_key);

        /// Enforce the 2:1 face-balance invariant across all levels by cascading
        /// refinement to coarse neighbors that differ by more than one level.
        std::size_t balance_2to1();

        /// Verify that no two face-adjacent leaves differ by more than one level.
        bool is_balanced_2to1() const;

        /// Execute one dynamic regrid cycle: mark -> resolve conflicts -> 2:1
        /// balance -> apply splits and merges. Returns the exact topology delta
        /// for field transfer / prolongation / restriction.
        RegridPlan regrid(const std::function<RegridMarker(const OctreeNodeKey &)> &marker);

        /// Partition active leaves along the Morton SFC according to per-leaf
        /// weights, returning the minimal migration plan across MPI ranks.
        MigrationPlan rebalance_sfc(int num_ranks,
                                    const std::function<double(const OctreeNodeKey &)> &weight_fn);

      private:
        int children_per_node() const noexcept
        {
            return dimension_ == 2 ? 4 : 8;
        }
        std::uint32_t root_index(std::uint32_t rx, std::uint32_t ry,
                                 std::uint32_t rz) const noexcept;
        void decode_root(std::uint32_t root, std::uint32_t &rx, std::uint32_t &ry,
                         std::uint32_t &rz) const noexcept;
        std::vector<core::FaceDirection> active_directions() const;
        bool has_finer_descendant(const OctreeNodeKey &key) const noexcept;

        int dimension_ = 3;
        std::uint32_t root_nx_ = 1;
        std::uint32_t root_ny_ = 1;
        std::uint32_t root_nz_ = 1;
        std::array<bool, 3> periodic_{false, false, false};
        std::uint32_t next_block_id_ = 0;

        std::unordered_map<OctreeNodeKey, LeafEntry, OctreeNodeKeyHash> leaves_;
        std::unordered_map<BlockId, OctreeNodeKey, BlockIdHash> id_to_key_;
    };

    /// Transport-agnostic block payload migration helper executing a
    /// `MigrationPlan` produced by `OctreeForest::rebalance_sfc`.
    /// Same-rank moves are skipped (data stays in place); cross-rank moves
    /// invoke the supplied P2P send/recv callbacks.
    template <typename PayloadT>
    inline std::size_t migrate_block_payloads(
        const MigrationPlan &plan, int my_rank,
        std::unordered_map<BlockId, PayloadT, BlockIdHash> &local_payloads,
        const std::function<void(int dst_rank, BlockId id, const PayloadT &payload)> &send_fn,
        const std::function<PayloadT(int src_rank, BlockId id)> &recv_fn)
    {
        std::size_t transferred = 0;
        for (const auto &move : plan.moves)
        {
            if (move.source_rank == move.destination_rank)
                continue;
            if (move.source_rank == my_rank)
            {
                auto it = local_payloads.find(move.block_id);
                if (it != local_payloads.end())
                {
                    send_fn(move.destination_rank, move.block_id, it->second);
                    local_payloads.erase(it);
                    ++transferred;
                }
            }
            else if (move.destination_rank == my_rank)
            {
                local_payloads.emplace(move.block_id, recv_fn(move.source_rank, move.block_id));
                ++transferred;
            }
        }
        return transferred;
    }

    /// Materialize the SFC-ordered leaves of an `OctreeForest` into a
    /// `BlockForest`-like container with per-block AMR level metadata.
    /// `add_block_fn(BlockId id, int level, int ox, int oy, int oz, int nx, int ny, int nz)`
    /// receives each leaf's logical extents scaled to the leaf's level (ratio 2):
    /// a level-`L` leaf has `root_block_n >> L` cells per axis (clamped to 1)
    /// and its origin is the leaf index multiplied by that cell size, so the
    /// leaves of a root block tile it exactly without overlap.
    template <typename AddBlockFn>
    inline std::size_t materialize_octree_leaves(const OctreeForest &forest, int root_block_nx,
                                                 int root_block_ny, int root_block_nz,
                                                 AddBlockFn &&add_block_fn, int owner_rank = -1)
    {
        std::size_t added = 0;
        for (const auto &key : forest.sfc_ordered_leaves())
        {
            const auto *leaf = forest.find(key);
            if (!leaf)
                continue;
            if (owner_rank >= 0 && leaf->rank != owner_rank)
                continue;
            const int lvl = static_cast<int>(key.level);
            const int shift = lvl < 31 ? lvl : 31;
            const int cell_nx = std::max(1, root_block_nx >> shift);
            const int cell_ny = std::max(1, root_block_ny >> shift);
            const int cell_nz = forest.dimension() >= 3 ? std::max(1, root_block_nz >> shift) : 1;
            const int ox = static_cast<int>(key.x) * cell_nx;
            const int oy = static_cast<int>(key.y) * cell_ny;
            const int oz = forest.dimension() >= 3 ? static_cast<int>(key.z) * cell_nz : 0;
            add_block_fn(leaf->block_id, lvl, ox, oy, oz, cell_nx, cell_ny, cell_nz);
            ++added;
        }
        return added;
    }

} // namespace opencal::domain
