#pragma once
// 分解拓扑：拥有全局/局部块集合、构造期校验全部几何不变量，并提供索引化 owner 查询。

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/block_id.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencal::domain
{
    class DecompositionTopology
    {
      public:
        static DecompositionTopology build(
            std::vector<BlockDomain> global_blocks, std::vector<BlockDomain> local_blocks,
            std::vector<int> owner_ranks, const GridGeometry &grid,
            const std::vector<core::Index> *local_storage_nodes = nullptr, int local_rank = -1,
            bool allow_partial_coverage = false)
        {
            ASSERT_ENSURE(!global_blocks.empty(), ConfigValidationFailed, "DecompositionTopology",
                          "block layout has no global block");
            ASSERT_ENSURE(!local_blocks.empty(), ConfigValidationFailed, "DecompositionTopology",
                          "block layout has no local block");

            std::unordered_map<core::Index, std::size_t> global_lookup;
            global_lookup.reserve(global_blocks.size());
            for (std::size_t index = 0; index < global_blocks.size(); ++index)
            {
                const core::Index block_id = global_blocks[index].block_id();
                (void)BlockId::from_index(block_id);
                ASSERT_ENSURE(global_lookup.emplace(block_id, index).second, ConfigValidationFailed,
                              "DecompositionTopology",
                              "global block id " + std::to_string(block_id) +
                                  " appears more than once");
            }

            std::unordered_map<core::Index, std::size_t> local_lookup_check;
            local_lookup_check.reserve(local_blocks.size());
            for (const auto &block : local_blocks)
            {
                const core::Index block_id = block.block_id();
                (void)BlockId::from_index(block_id);
                ASSERT_ENSURE(local_lookup_check.emplace(block_id, 0).second,
                              ConfigValidationFailed, "DecompositionTopology",
                              "local block id " + std::to_string(block_id) +
                                  " appears more than once");
                const auto it = global_lookup.find(block_id);
                ASSERT_ENSURE(it != global_lookup.end(), ConfigValidationFailed,
                              "DecompositionTopology",
                              "local block id " + std::to_string(block_id) +
                                  " is missing from the global block set");
                ASSERT_ENSURE(same_block_geometry(block, global_blocks[it->second]),
                              ConfigValidationFailed, "DecompositionTopology",
                              "local block id " + std::to_string(block_id) +
                                  " disagrees with the geometry of its global block");
            }

            if (owner_ranks.empty())
                owner_ranks.assign(global_blocks.size(), 0);
            else
                ASSERT_ENSURE(owner_ranks.size() == global_blocks.size(), ConfigValidationFailed,
                              "DecompositionTopology",
                              "owner rank list size " + std::to_string(owner_ranks.size()) +
                                  " does not match the global block count " +
                                  std::to_string(global_blocks.size()));
            for (std::size_t index = 0; index < owner_ranks.size(); ++index)
            {
                ASSERT_ENSURE(
                    owner_ranks[index] >= 0, ConfigValidationFailed, "DecompositionTopology",
                    "owner rank " + std::to_string(owner_ranks[index]) + " of global block id " +
                        std::to_string(global_blocks[index].block_id()) + " is negative");
            }

            auto storage = std::make_unique<Storage>(
                grid, std::move(global_blocks), std::move(owner_ranks), std::move(local_blocks));

            storage->global_ids.reserve(storage->global_blocks.size());
            storage->global_inner_boxes.reserve(storage->global_blocks.size());
            storage->global_lookup.reserve(storage->global_blocks.size());

            constexpr core::Index kMaxIndex = std::numeric_limits<core::Index>::max();
            core::Index covered_volume = 0;
            for (std::size_t index = 0; index < storage->global_blocks.size(); ++index)
            {
                const BlockDomain &block = storage->global_blocks[index];
                BlockGeometry geometry(block, storage->grid);
                const core::LatticeBox inner = geometry.inner_box();
                ASSERT_ENSURE(!inner.empty(), ConfigValidationFailed, "DecompositionTopology",
                              "global block id " + std::to_string(block.block_id()) +
                                  " has an empty interior");
                ASSERT_ENSURE(inner.lo.x >= storage->grid.box().lo.x &&
                                  inner.lo.y >= storage->grid.box().lo.y &&
                                  inner.lo.z >= storage->grid.box().lo.z &&
                                  inner.hi.x <= storage->grid.box().hi.x &&
                                  inner.hi.y <= storage->grid.box().hi.y &&
                                  inner.hi.z <= storage->grid.box().hi.z,
                              ConfigValidationFailed, "DecompositionTopology",
                              "global block id " + std::to_string(block.block_id()) +
                                  " interior lies outside the global domain");

                const core::Index volume = static_cast<core::Index>(inner.volume());
                ASSERT_ENSURE(covered_volume <= kMaxIndex - volume, ConfigValidationFailed,
                              "DecompositionTopology",
                              "global block interior volume overflows the storage index");
                covered_volume += volume;

                const BlockId block_id = BlockId::from_index(block.block_id());
                storage->global_ids.push_back(block_id);
                storage->global_inner_boxes.push_back(inner);
                storage->global_lookup.emplace(block_id.value(), index);
            }
            storage->order.resize(storage->global_blocks.size());
            std::iota(storage->order.begin(), storage->order.end(), std::size_t(0));
            storage->nodes.reserve(storage->order.size() * 2);
            storage->root = build_bvh(*storage, 0, storage->order.size());

            // Query the BVH for prior blocks whose interiors overlap the current
            // one; report the earliest pair to keep diagnostics deterministic.
            // Overlap is checked before volume coverage so an overlapping block
            // reports the precise pair rather than the downstream volume error.
            for (std::size_t index = 1; index < storage->global_blocks.size(); ++index)
            {
                const std::optional<std::size_t> previous = find_first_overlap_in_bvh(
                    *storage, storage->root, storage->global_inner_boxes[index],
                    static_cast<std::size_t>(index));
                ASSERT_ENSURE(
                    !previous.has_value(), ConfigValidationFailed, "DecompositionTopology",
                    "global block interiors of ids " +
                        std::to_string(storage->global_blocks[*previous].block_id()) + " and " +
                        std::to_string(storage->global_blocks[index].block_id()) + " overlap");
            }
            if (!allow_partial_coverage)
                ASSERT_ENSURE(covered_volume ==
                                  static_cast<core::Index>(storage->grid.box().volume()),
                              ConfigValidationFailed, "DecompositionTopology",
                              "global block interiors do not cover the global domain (covered " +
                                  std::to_string(covered_volume) + " of " +
                                  std::to_string(storage->grid.box().volume()) + " cells)");

            if (local_rank >= 0)
            {
                for (std::size_t index = 0; index < storage->local_blocks.size(); ++index)
                {
                    const BlockId block_id =
                        BlockId::from_index(storage->local_blocks[index].block_id());
                    const auto global_it = storage->global_lookup.find(block_id.value());
                    ASSERT_ENSURE(global_it != storage->global_lookup.end(), ConfigValidationFailed,
                                  "DecompositionTopology",
                                  "local block id " + std::to_string(block_id.value()) +
                                      " is missing from the global block set");
                    ASSERT_ENSURE(storage->owner_ranks[global_it->second] == local_rank,
                                  ConfigValidationFailed, "DecompositionTopology",
                                  "local block id " + std::to_string(block_id.value()) +
                                      " is owned by rank " +
                                      std::to_string(storage->owner_ranks[global_it->second]) +
                                      ", not local rank " + std::to_string(local_rank));
                }
            }

            if (local_storage_nodes != nullptr)
            {
                ASSERT_ENSURE(local_storage_nodes->size() == storage->local_blocks.size(),
                              ConfigValidationFailed, "DecompositionTopology",
                              "local storage node list size " +
                                  std::to_string(local_storage_nodes->size()) +
                                  " does not match the local block count " +
                                  std::to_string(storage->local_blocks.size()));
                for (std::size_t index = 0; index < storage->local_blocks.size(); ++index)
                {
                    const core::Index expected = storage->local_blocks[index].total_nodes();
                    ASSERT_ENSURE((*local_storage_nodes)[index] == expected, ConfigValidationFailed,
                                  "DecompositionTopology",
                                  "local block id " +
                                      std::to_string(storage->local_blocks[index].block_id()) +
                                      " storage has " +
                                      std::to_string((*local_storage_nodes)[index]) +
                                      " nodes, expected " + std::to_string(expected));
                }
            }

            storage->local_geometries.reserve(storage->local_blocks.size());
            storage->local_lookup.reserve(storage->local_blocks.size());
            for (std::size_t index = 0; index < storage->local_blocks.size(); ++index)
            {
                const BlockDomain &block = storage->local_blocks[index];
                storage->local_geometries.emplace_back(block, storage->grid);
                storage->local_lookup.emplace(BlockId::from_index(block.block_id()).value(), index);
            }

            return DecompositionTopology(std::move(storage));
        }

        DecompositionTopology(const DecompositionTopology &) = delete;
        DecompositionTopology &operator=(const DecompositionTopology &) = delete;
        DecompositionTopology(DecompositionTopology &&) noexcept = default;
        DecompositionTopology &operator=(DecompositionTopology &&) noexcept = default;

        const GridGeometry &grid() const noexcept
        {
            return storage_->grid;
        }

        std::size_t global_block_count() const noexcept
        {
            return storage_->global_blocks.size();
        }

        std::size_t local_block_count() const noexcept
        {
            return storage_->local_geometries.size();
        }

        const BlockDomain &global_block(std::size_t global_block_position) const noexcept
        {
            return storage_->global_blocks[global_block_position];
        }

        int global_owner_rank(std::size_t global_block_position) const noexcept
        {
            return storage_->owner_ranks[global_block_position];
        }

        const BlockGeometry &local_block(std::size_t local_index) const noexcept
        {
            return storage_->local_geometries[local_index];
        }

        std::optional<BlockId> owner_of(const core::LatticeIndex &global_cell) const noexcept
        {
            if (!storage_ || !storage_->grid.box().contains(global_cell) ||
                storage_->root == kNoChild)
                return std::nullopt;
            const auto owner_index = find_in_bvh(*storage_, storage_->root, global_cell);
            if (!owner_index)
                return std::nullopt;
            return storage_->global_ids[*owner_index];
        }

        std::optional<std::size_t> local_index_of(BlockId block_id) const noexcept
        {
            if (!storage_)
                return std::nullopt;
            const auto it = storage_->local_lookup.find(block_id.value());
            if (it == storage_->local_lookup.end())
                return std::nullopt;
            return it->second;
        }

        std::optional<std::size_t> global_index_of(BlockId block_id) const noexcept
        {
            if (!storage_)
                return std::nullopt;
            const auto it = storage_->global_lookup.find(block_id.value());
            if (it == storage_->global_lookup.end())
                return std::nullopt;
            return it->second;
        }

      private:
        static constexpr std::uint32_t kNoChild = std::numeric_limits<std::uint32_t>::max();
        static constexpr std::size_t kLeafSize = 4;

        struct BvhNode
        {
            core::LatticeBox bounds{};
            std::size_t first = 0;
            std::size_t last = 0;
            std::uint32_t left = kNoChild;
            std::uint32_t right = kNoChild;

            bool is_leaf() const noexcept
            {
                return left == kNoChild;
            }
        };

        struct Storage
        {
            Storage(const GridGeometry &grid_in, std::vector<BlockDomain> global_blocks_in,
                    std::vector<int> owner_ranks_in, std::vector<BlockDomain> local_blocks_in)
                : grid(grid_in), global_blocks(std::move(global_blocks_in)),
                  owner_ranks(std::move(owner_ranks_in)), local_blocks(std::move(local_blocks_in))
            {
            }

            GridGeometry grid;
            std::vector<BlockDomain> global_blocks;
            std::vector<int> owner_ranks;
            std::vector<BlockDomain> local_blocks;
            std::vector<BlockId> global_ids;
            std::vector<core::LatticeBox> global_inner_boxes;
            std::vector<BlockGeometry> local_geometries;
            std::unordered_map<std::uint32_t, std::size_t> global_lookup;
            std::unordered_map<std::uint32_t, std::size_t> local_lookup;
            std::vector<std::size_t> order;
            std::vector<BvhNode> nodes;
            std::uint32_t root = kNoChild;
        };

        explicit DecompositionTopology(std::unique_ptr<Storage> storage) noexcept
            : storage_(std::move(storage))
        {
        }

        static bool same_block_geometry(const BlockDomain &lhs, const BlockDomain &rhs) noexcept
        {
            if (lhs.nx() != rhs.nx() || lhs.ny() != rhs.ny() || lhs.nz() != rhs.nz() ||
                lhs.halo_x() != rhs.halo_x() || lhs.halo_y() != rhs.halo_y() ||
                lhs.halo_z() != rhs.halo_z() || lhs.off_x() != rhs.off_x() ||
                lhs.off_y() != rhs.off_y() || lhs.off_z() != rhs.off_z() ||
                lhs.level() != rhs.level() || lhs.per_x() != rhs.per_x() ||
                lhs.per_y() != rhs.per_y() || lhs.per_z() != rhs.per_z())
                return false;
            for (const core::FaceDirection direction :
                 {core::FaceDirection::XNeg, core::FaceDirection::XPos, core::FaceDirection::YNeg,
                  core::FaceDirection::YPos, core::FaceDirection::ZNeg, core::FaceDirection::ZPos})
            {
                if (lhs.face_role(direction) != rhs.face_role(direction))
                    return false;
            }
            return true;
        }

        static bool boxes_overlap(const core::LatticeBox &lhs, const core::LatticeBox &rhs) noexcept
        {
            return lhs.lo.x < rhs.hi.x && rhs.lo.x < lhs.hi.x && lhs.lo.y < rhs.hi.y &&
                   rhs.lo.y < lhs.hi.y && lhs.lo.z < rhs.hi.z && rhs.lo.z < lhs.hi.z;
        }

        static core::LatticeIndex box_center(const core::LatticeBox &box) noexcept
        {
            return core::LatticeIndex{(box.lo.x + box.hi.x) / 2, (box.lo.y + box.hi.y) / 2,
                                      (box.lo.z + box.hi.z) / 2};
        }

        static int center_axis(const core::LatticeIndex &center, int axis) noexcept
        {
            if (axis == 0)
                return center.x;
            if (axis == 1)
                return center.y;
            return center.z;
        }

        static std::uint32_t build_bvh(Storage &storage, std::size_t first, std::size_t last)
        {
            core::LatticeBox bounds = storage.global_inner_boxes[storage.order[first]];
            for (std::size_t index = first + 1; index < last; ++index)
            {
                const core::LatticeBox &box = storage.global_inner_boxes[storage.order[index]];
                bounds.lo.x = std::min(bounds.lo.x, box.lo.x);
                bounds.lo.y = std::min(bounds.lo.y, box.lo.y);
                bounds.lo.z = std::min(bounds.lo.z, box.lo.z);
                bounds.hi.x = std::max(bounds.hi.x, box.hi.x);
                bounds.hi.y = std::max(bounds.hi.y, box.hi.y);
                bounds.hi.z = std::max(bounds.hi.z, box.hi.z);
            }

            if (last - first <= kLeafSize)
            {
                BvhNode node;
                node.bounds = bounds;
                node.first = first;
                node.last = last;
                const std::uint32_t node_index = static_cast<std::uint32_t>(storage.nodes.size());
                storage.nodes.push_back(node);
                return node_index;
            }

            int min_center[3] = {0, 0, 0};
            int max_center[3] = {0, 0, 0};
            const core::LatticeIndex first_center =
                box_center(storage.global_inner_boxes[storage.order[first]]);
            min_center[0] = max_center[0] = first_center.x;
            min_center[1] = max_center[1] = first_center.y;
            min_center[2] = max_center[2] = first_center.z;
            for (std::size_t index = first + 1; index < last; ++index)
            {
                const core::LatticeIndex center =
                    box_center(storage.global_inner_boxes[storage.order[index]]);
                min_center[0] = std::min(min_center[0], center.x);
                max_center[0] = std::max(max_center[0], center.x);
                min_center[1] = std::min(min_center[1], center.y);
                max_center[1] = std::max(max_center[1], center.y);
                min_center[2] = std::min(min_center[2], center.z);
                max_center[2] = std::max(max_center[2], center.z);
            }
            int axis = 0;
            if (max_center[1] - min_center[1] > max_center[axis] - min_center[axis])
                axis = 1;
            if (max_center[2] - min_center[2] > max_center[axis] - min_center[axis])
                axis = 2;

            const std::size_t middle = first + (last - first) / 2;
            std::nth_element(storage.order.begin() + static_cast<std::ptrdiff_t>(first),
                             storage.order.begin() + static_cast<std::ptrdiff_t>(middle),
                             storage.order.begin() + static_cast<std::ptrdiff_t>(last),
                             [&storage, axis](std::size_t lhs, std::size_t rhs)
                             {
                                 const core::LatticeIndex lhs_center =
                                     box_center(storage.global_inner_boxes[lhs]);
                                 const core::LatticeIndex rhs_center =
                                     box_center(storage.global_inner_boxes[rhs]);
                                 return center_axis(lhs_center, axis) <
                                        center_axis(rhs_center, axis);
                             });

            const std::uint32_t left = build_bvh(storage, first, middle);
            const std::uint32_t right = build_bvh(storage, middle, last);
            BvhNode node;
            node.bounds = bounds;
            node.left = left;
            node.right = right;
            const std::uint32_t node_index = static_cast<std::uint32_t>(storage.nodes.size());
            storage.nodes.push_back(node);
            return node_index;
        }

        static std::optional<std::size_t> find_first_overlap_in_bvh(const Storage &storage,
                                                                    std::uint32_t node_index,
                                                                    const core::LatticeBox &query,
                                                                    std::size_t limit) noexcept
        {
            if (!boxes_overlap(storage.nodes[node_index].bounds, query))
                return std::nullopt;
            const BvhNode &node = storage.nodes[node_index];
            if (node.is_leaf())
            {
                std::optional<std::size_t> best;
                for (std::size_t position = node.first; position < node.last; ++position)
                {
                    const std::size_t block_index = storage.order[position];
                    if (block_index >= limit)
                        continue;
                    if (boxes_overlap(storage.global_inner_boxes[block_index], query))
                    {
                        if (!best || block_index < *best)
                            best = block_index;
                    }
                }
                return best;
            }
            const std::optional<std::size_t> left =
                find_first_overlap_in_bvh(storage, node.left, query, limit);
            const std::optional<std::size_t> right =
                find_first_overlap_in_bvh(storage, node.right, query, limit);
            if (!left)
                return right;
            if (!right)
                return left;
            return std::min(*left, *right);
        }

        static std::optional<std::size_t> find_in_bvh(const Storage &storage,
                                                      std::uint32_t node_index,
                                                      const core::LatticeIndex &cell) noexcept
        {
            const BvhNode &node = storage.nodes[node_index];
            if (!node.bounds.contains(cell))
                return std::nullopt;
            if (node.is_leaf())
            {
                for (std::size_t index = node.first; index < node.last; ++index)
                {
                    const std::size_t block_index = storage.order[index];
                    if (storage.global_inner_boxes[block_index].contains(cell))
                        return block_index;
                }
                return std::nullopt;
            }
            const std::optional<std::size_t> left = find_in_bvh(storage, node.left, cell);
            if (left)
                return left;
            return find_in_bvh(storage, node.right, cell);
        }

        std::unique_ptr<Storage> storage_;
    };
} // namespace opencal::domain
