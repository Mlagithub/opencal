#pragma once

#include <OpenCAL/domain/block.hpp>

#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencal
{

    // Forward declaration — full definition in core/config.hpp
    struct GridSpec;

    namespace domain
    {

        /**
         * @brief Collection of Blocks + global domain metadata.
         *
         * BlockForest is the container for all Block instances that make up a
         * decomposed domain.  It owns the global GridSpec (immutable physical
         * domain description), provides spatial queries across blocks, and
         * stores inter-block adjacency and AMR octree relationships.
         */
        class BlockForest
        {
          public:
            BlockForest();
            ~BlockForest();

            // Movable but not copyable (owns GridSpec via unique_ptr).
            BlockForest(BlockForest &&) noexcept;
            BlockForest &operator=(BlockForest &&) noexcept;

            // =========================================================================
            //  Block management
            // =========================================================================

            void add_block(core::Index id, core::Index nx, core::Index ny, core::Index nz = 1,
                           int halo_radius = 1)
            {
                auto b = std::make_shared<BlockDomain>(id, nx, ny, nz, halo_radius);
                id_to_index_[id] = blocks_.size();
                blocks_.push_back(std::move(b));
            }
            void add_block(std::shared_ptr<BlockDomain> block)
            {
                if (!block)
                    return;
                id_to_index_[block->block_id()] = blocks_.size();
                blocks_.push_back(std::move(block));
            }

            bool remove_block(core::Index id)
            {
                auto it = id_to_index_.find(id);
                if (it == id_to_index_.end())
                    return false;
                const std::size_t idx = it->second;
                const std::size_t last = blocks_.size() - 1;
                if (idx != last)
                {
                    blocks_[idx] = std::move(blocks_[last]);
                    id_to_index_[blocks_[idx]->block_id()] = idx;
                }
                blocks_.pop_back();
                id_to_index_.erase(it);
                adjacency_.clear();
                global_offsets_.erase(id);
                block_to_rank_.erase(id);
                parent_.erase(id);
                children_.erase(id);
                return true;
            }

            const std::vector<std::shared_ptr<BlockDomain>> &blocks() const
            {
                return blocks_;
            }
            size_t num_blocks() const
            {
                return blocks_.size();
            }

            BlockDomain *get_block(core::Index id)
            {
                auto it = id_to_index_.find(id);
                return (it != id_to_index_.end()) ? blocks_[it->second].get() : nullptr;
            }
            const BlockDomain *get_block(core::Index id) const
            {
                auto it = id_to_index_.find(id);
                return (it != id_to_index_.end()) ? blocks_[it->second].get() : nullptr;
            }

            // =========================================================================
            //  Global domain description (immutable after initialisation)
            // =========================================================================

            /// Set the global GridSpec.  Must be called once before any query.
            void set_global_grid(const GridSpec &gs);
            /// Get a const reference to the global GridSpec.
            const GridSpec &global_grid() const;

            core::Index global_Nx() const;
            core::Index global_Ny() const;
            core::Index global_Nz() const;

            bool global_per_x() const;
            bool global_per_y() const;
            bool global_per_z() const;

            // =========================================================================
            //  Spatial queries
            // =========================================================================

            /**
             * @brief Find the block whose inner (owned) region contains the global cell.
             *
             * Halo layers are excluded because they belong to the neighbouring block;
             * returning nullptr for a halo cell prevents two blocks from claiming the
             * same global coordinate.  The global GridSpec must have been set first so
             * that the block geometry resolves periodic coordinates consistently.
             * For AMR, the optional `level` parameter restricts the search.
             */
            BlockDomain *find_containing(int gi, int gj, int gk, int level = 0);
            const BlockDomain *find_containing(int gi, int gj, int gk, int level = 0) const;

            /**
             * @brief 每个块的流体节点数，顺序与 blocks() 一致。
             *
             * 全局标志场按全局下标存储，块的内部节点按块内下标存储；只有森林同时
             * 持有全局尺寸和块偏移，能正确对齐两者。调用方（装配层）在自己的上下文
             * 里做这件事很容易读错区域，所以查询放在这里，balancer 只消费结果。
             */
            std::vector<core::Index> fluid_node_counts(const FlagField &global_flags) const;

            // =========================================================================
            //  Per-block global offset
            // =========================================================================

            void set_global_offset(core::Index block_id, core::Index ox, core::Index oy,
                                   core::Index oz);

            struct Offset
            {
                core::Index x = 0, y = 0, z = 0;
            };
            Offset global_offset(core::Index block_id) const;

            // =========================================================================
            //  Inter-block adjacency (for communication)
            // =========================================================================

            void set_neighbor(core::Index block_id, int direction, core::Index neighbor_id)
            {
                adjacency_[{block_id, direction}] = neighbor_id;
            }
            core::Index get_neighbor_block(core::Index block_id, int direction) const
            {
                auto it = adjacency_.find({block_id, direction});
                return (it != adjacency_.end()) ? it->second : static_cast<core::Index>(-1);
            }

            // =========================================================================
            //  MPI rank mapping
            // =========================================================================

            void set_block_rank(core::Index block_id, int rank)
            {
                block_to_rank_[block_id] = rank;
            }
            int block_rank(core::Index block_id) const
            {
                auto it = block_to_rank_.find(block_id);
                return (it != block_to_rank_.end()) ? it->second : -1;
            }

            // =========================================================================
            //  Octree hierarchy (AMR)
            // =========================================================================

            void set_parent(core::Index child_id, core::Index parent_id)
            {
                parent_[child_id] = parent_id;
            }
            core::Index parent_id_of(core::Index child_id) const
            {
                auto it = parent_.find(child_id);
                return (it != parent_.end()) ? it->second : static_cast<core::Index>(-1);
            }
            BlockDomain *parent_of(core::Index child_id)
            {
                return get_block(parent_id_of(child_id));
            }

            void add_child(core::Index parent_id, core::Index child_id)
            {
                children_[parent_id].push_back(child_id);
            }
            const std::vector<core::Index> &child_ids_of(core::Index parent_id) const
            {
                static const std::vector<core::Index> empty;
                auto it = children_.find(parent_id);
                return (it != children_.end()) ? it->second : empty;
            }
            std::vector<BlockDomain *> children_of(core::Index parent_id)
            {
                std::vector<BlockDomain *> result;
                auto it = children_.find(parent_id);
                if (it != children_.end())
                {
                    for (auto cid : it->second)
                        if (auto *b = get_block(cid))
                            result.push_back(b);
                }
                return result;
            }

          private:
            std::vector<std::shared_ptr<BlockDomain>> blocks_;
            std::unordered_map<core::Index, std::size_t> id_to_index_;

            /// Global physical domain description (PIMPL — avoids pulling grid_spec.hpp
            /// into every consumer, which would conflict with gtest internals on MSVC).
            struct GlobalGrid;
            std::unique_ptr<GlobalGrid> global_;

            // direction -> neighbor block id
            std::map<std::pair<core::Index, int>, core::Index> adjacency_;

            // Octree relationships
            std::unordered_map<core::Index, core::Index> parent_;
            std::unordered_map<core::Index, std::vector<core::Index>> children_;

            // Per-block global origin
            std::unordered_map<core::Index, Offset> global_offsets_;

            // Block → MPI rank mapping
            std::unordered_map<core::Index, int> block_to_rank_;
        };

    } // namespace domain
} // namespace opencal
