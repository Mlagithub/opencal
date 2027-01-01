#pragma once
// ============================================================================
//  regrid_pipeline.hpp — dynamic AMR regrid driver and cell-centred field
//  transfer helpers
// ============================================================================
//
//  Connects the pieces that make a dynamic regrid usable:
//    1. marker function -> OctreeForest::regrid (splits/merges + 2:1 balance)
//    2. SFC weighted rebalance -> MigrationPlan
//    3. leaf materialization with per-block level metadata
//    4. transport-agnostic payload migration (same-rank stays in place)
//
//  The scalar-field helpers provide conservative cell-centred transfer for
//  block payloads: refinement replicates a parent cell into its 2^D children
//  and coarsening averages the children back, so total mass is preserved up
//  to floating-point rounding.

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/octree_forest.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencal::domain
{

    /// Cell-centred scalar field carried by one leaf block (row-major, x fastest).
    struct BlockScalarField
    {
        std::vector<core::real_t> data;
        int nx = 0;
        int ny = 0;
        int nz = 1;

        core::real_t at(int x, int y, int z) const
        {
            return data[static_cast<std::size_t>(x + nx * (y + ny * z))];
        }
        core::real_t &at(int x, int y, int z)
        {
            return data[static_cast<std::size_t>(x + nx * (y + ny * z))];
        }
        double sum() const
        {
            double total = 0.0;
            for (const core::real_t v : data)
                total += static_cast<double>(v);
            return total;
        }
    };

    /// Conservative prolongation to one child leaf.
    ///
    /// A child block keeps the parent's cell count (block size is fixed, the
    /// cell size halves), so the union of the 2^D children doubles the cell
    /// resolution.  `child_x/y/z` select the octant inside the parent (0/1 per
    /// axis); each child cell samples the parent cell that contains it.
    inline BlockScalarField refine_block_field(const BlockScalarField &parent, int child_x,
                                               int child_y, int child_z)
    {
        ASSERT_ENSURE(parent.nx > 0 && parent.ny > 0 && parent.nz > 0, InvalidArgument,
                      "BlockScalarField", "parent field has empty extents");
        const int dim = parent.nz > 1 ? 3 : 2;
        BlockScalarField child;
        child.nx = parent.nx;
        child.ny = parent.ny;
        child.nz = parent.nz;
        child.data.resize(parent.data.size());
        for (int z = 0; z < child.nz; ++z)
            for (int y = 0; y < child.ny; ++y)
                for (int x = 0; x < child.nx; ++x)
                {
                    const int global_x = child_x * parent.nx + x;
                    const int global_y = child_y * parent.ny + y;
                    const int global_z = dim == 3 ? child_z * parent.nz + z : 0;
                    child.at(x, y, z) =
                        parent.at(global_x / 2, global_y / 2, dim == 3 ? global_z / 2 : 0);
                }
        return child;
    }

    /// Conservative restriction: averages the 2^D sibling fields back onto the
    /// parent grid.  `children` must hold exactly 4 (2D) or 8 (3D) fields of the
    /// parent's cell count, ordered by child index (bit 0 = x, bit 1 = y, bit 2 = z).
    inline BlockScalarField coarsen_block_fields(
        const std::vector<const BlockScalarField *> &children)
    {
        ASSERT_ENSURE(!children.empty(), InvalidArgument, "BlockScalarField",
                      "coarsening needs at least one child field");
        const std::size_t child_count = children.size();
        ASSERT_ENSURE(child_count == 4u || child_count == 8u, InvalidArgument, "BlockScalarField",
                      "coarsening expects 4 (2D) or 8 (3D) sibling fields");
        const int dim = child_count == 4u ? 2 : 3;
        const BlockScalarField &first = *children.front();
        for (const BlockScalarField *child : children)
            ASSERT_ENSURE(child != nullptr && child->nx == first.nx && child->ny == first.ny &&
                              child->nz == first.nz,
                          InvalidArgument, "BlockScalarField",
                          "sibling fields disagree on extents");
        ASSERT_ENSURE(first.nx > 0 && first.ny > 0 && first.nz > 0, InvalidArgument,
                      "BlockScalarField", "child field has empty extents");

        BlockScalarField parent;
        parent.nx = first.nx;
        parent.ny = first.ny;
        parent.nz = first.nz;
        parent.data.resize(static_cast<std::size_t>(parent.nx) * parent.ny * parent.nz);

        const int n = first.nx;
        const double inv = 1.0 / static_cast<double>(child_count);
        for (int z = 0; z < parent.nz; ++z)
            for (int y = 0; y < parent.ny; ++y)
                for (int x = 0; x < parent.nx; ++x)
                {
                    double sum = 0.0;
                    for (int offset_z = 0; offset_z < (dim == 3 ? 2 : 1); ++offset_z)
                        for (int offset_y = 0; offset_y < 2; ++offset_y)
                            for (int offset_x = 0; offset_x < 2; ++offset_x)
                            {
                                // Refined cell index in the union grid [0, 2N).
                                const int union_x = 2 * x + offset_x;
                                const int union_y = 2 * y + offset_y;
                                const int union_z = dim == 3 ? 2 * z + offset_z : 0;
                                const int cx = union_x / n;
                                const int cy = union_y / n;
                                const int cz = dim == 3 ? union_z / n : 0;
                                const std::size_t c =
                                    static_cast<std::size_t>(cx + 2 * cy + 4 * cz);
                                ASSERT_ENSURE(c < child_count, InvalidArgument, "BlockScalarField",
                                              "refined index maps outside the sibling set");
                                sum += static_cast<double>(children[c]->at(
                                    union_x % n, union_y % n, dim == 3 ? union_z % n : 0));
                            }
                    parent.at(x, y, z) = static_cast<core::real_t>(sum * inv);
                }
        return parent;
    }

    /// Apply a `RegridPlan` to scalar-field payloads:
    ///   - split: every child block receives the refined parent field;
    ///   - merge: the parent block receives the averaged children.
    /// Returns the number of fields created or replaced.
    inline std::size_t apply_regrid_scalar_payloads(
        const RegridPlan &plan, std::unordered_map<BlockId, BlockScalarField, BlockIdHash> &fields)
    {
        std::size_t touched = 0;
        for (const OctreeSplitEvent &split : plan.splits)
        {
            auto parent = fields.find(split.parent_block);
            if (parent == fields.end())
                continue;
            const BlockScalarField source = parent->second;
            for (std::size_t i = 0; i < split.child_keys.size() && i < split.child_blocks.size();
                 ++i)
            {
                const OctreeNodeKey &key = split.child_keys[i];
                const int cx = static_cast<int>(key.x & 1u);
                const int cy = static_cast<int>(key.y & 1u);
                const int cz = static_cast<int>(key.z & 1u);
                fields[split.child_blocks[i]] = refine_block_field(source, cx, cy, cz);
                ++touched;
            }
            fields.erase(parent);
        }
        for (const OctreeMergeEvent &merge : plan.merges)
        {
            std::vector<const BlockScalarField *> children;
            bool all_present = true;
            for (const BlockId id : merge.child_blocks)
            {
                auto it = fields.find(id);
                if (it == fields.end())
                {
                    all_present = false;
                    break;
                }
                children.push_back(&it->second);
            }
            if (!all_present || children.empty())
                continue;
            fields[merge.parent_block] = coarsen_block_fields(children);
            for (const BlockId id : merge.child_blocks)
                fields.erase(id);
            ++touched;
        }
        return touched;
    }

    /// Outcome of one dynamic regrid + rebalance cycle.
    struct RegridCycleResult
    {
        RegridPlan regrid;
        MigrationPlan migration;
        std::size_t leaves = 0;
        std::size_t payloads_moved = 0;
        double imbalance_ratio = 0.0;
    };

    /// Run one dynamic-AMR cycle on `forest`:
    ///   marker -> regrid (split/merge + 2:1 balance) -> SFC rebalance ->
    ///   payload migration (same-rank moves stay in place).
    /// `payloads` is mutated in place; cross-rank moves use `send_fn`/`recv_fn`.
    template <typename PayloadT>
    RegridCycleResult run_regrid_cycle(
        OctreeForest &forest, const std::function<RegridMarker(const OctreeNodeKey &)> &marker,
        int rank_count, const std::function<double(const OctreeNodeKey &)> &weight, int my_rank,
        std::unordered_map<BlockId, PayloadT, BlockIdHash> &payloads,
        const std::function<void(int, BlockId, const PayloadT &)> &send_fn,
        const std::function<PayloadT(int, BlockId)> &recv_fn)
    {
        RegridCycleResult result;
        result.regrid = forest.regrid(marker);
        result.migration = forest.rebalance_sfc(rank_count, weight);
        result.imbalance_ratio = result.migration.imbalance_ratio;
        result.payloads_moved =
            migrate_block_payloads<PayloadT>(result.migration, my_rank, payloads, send_fn, recv_fn);
        result.leaves = forest.num_leaves();
        return result;
    }

    /// Convenience wrapper for scalar-field payloads: regrid, transfer fields
    /// across the split/merge events, rebalance and migrate cross-rank
    /// payloads in one call.
    inline RegridCycleResult run_scalar_regrid_cycle(
        OctreeForest &forest, const std::function<RegridMarker(const OctreeNodeKey &)> &marker,
        int rank_count, const std::function<double(const OctreeNodeKey &)> &weight, int my_rank,
        std::unordered_map<BlockId, BlockScalarField, BlockIdHash> &fields,
        const std::function<void(int, BlockId, const BlockScalarField &)> &send_fn,
        const std::function<BlockScalarField(int, BlockId)> &recv_fn)
    {
        RegridCycleResult result;
        result.regrid = forest.regrid(marker);
        apply_regrid_scalar_payloads(result.regrid, fields);
        result.migration = forest.rebalance_sfc(rank_count, weight);
        result.imbalance_ratio = result.migration.imbalance_ratio;
        result.payloads_moved = migrate_block_payloads<BlockScalarField>(result.migration, my_rank,
                                                                         fields, send_fn, recv_fn);
        result.leaves = forest.num_leaves();
        return result;
    }

    /// Materialize the leaves owned by `my_rank` into a caller-supplied
    /// `BlockForest` (block id, level, global origin and level-scaled extents).
    /// `halo_radius` grows the local memory extents by the halo on every
    /// decomposed axis (a 2D leaf keeps nz == 1).
    inline std::size_t materialize_owned_leaves(const OctreeForest &forest, int my_rank,
                                                int root_block_nx, int root_block_ny,
                                                int root_block_nz, BlockForest &out,
                                                int halo_radius = 0)
    {
        ASSERT_ENSURE(halo_radius >= 0, InvalidArgument, "materialize_owned_leaves",
                      "halo radius must be non-negative");
        return materialize_octree_leaves(
            forest, root_block_nx, root_block_ny, root_block_nz,
            [&](BlockId id, int level, int ox, int oy, int oz, int nx, int ny, int nz)
            {
                const core::Index lx = static_cast<core::Index>(nx + 2 * halo_radius);
                const core::Index ly = static_cast<core::Index>(ny + 2 * halo_radius);
                const core::Index lz = static_cast<core::Index>(nz > 1 ? nz + 2 * halo_radius : 1);
                const int hz = nz > 1 ? halo_radius : 0;
                auto block = std::make_shared<BlockDomain>(id.value(), lx, ly, lz, halo_radius,
                                                           halo_radius, hz);
                block->set_level(level);
                block->set_global_offset(static_cast<core::Index>(ox), static_cast<core::Index>(oy),
                                         static_cast<core::Index>(oz));
                out.add_block(std::move(block));
            },
            my_rank);
    }

} // namespace opencal::domain
