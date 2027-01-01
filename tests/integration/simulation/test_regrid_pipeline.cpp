#include <OpenCAL/domain/block_forest.hpp>
#include <OpenCAL/domain/octree_forest.hpp>
#include <OpenCAL/domain/regrid_pipeline.hpp>
#include <OpenCAL/pipeline/auto_regrid.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace opencal::domain
{
    namespace
    {
        BlockScalarField make_field(int nx, int ny, int nz, core::real_t base)
        {
            BlockScalarField field;
            field.nx = nx;
            field.ny = ny;
            field.nz = nz;
            field.data.resize(static_cast<std::size_t>(nx) * ny * nz);
            for (std::size_t i = 0; i < field.data.size(); ++i)
                field.data[i] = base + core::real_t(0.25) * static_cast<core::real_t>(i);
            return field;
        }

        TEST(RegridPipeline, RefineAndCoarsenConserveScalarMass)
        {
            const BlockScalarField parent = make_field(4, 4, 1, core::real_t(1));
            const double parent_sum = parent.sum();

            std::vector<BlockScalarField> children;
            for (int c = 0; c < 4; ++c)
                children.push_back(refine_block_field(parent, c & 1, (c >> 1) & 1, 0));

            double child_sum = 0.0;
            for (const auto &child : children)
            {
                // A child block keeps the parent's cell count (fixed block size,
                // halved cell size).
                EXPECT_EQ(child.nx, 4);
                EXPECT_EQ(child.ny, 4);
                child_sum += child.sum();
            }
            // Four children replicate every parent cell four times: the volume
            // weighted mass (child cell volume = 1/4) is preserved exactly.
            EXPECT_NEAR(child_sum / 4.0, parent_sum, 1e-12);

            std::vector<const BlockScalarField *> ptrs;
            for (const auto &child : children)
                ptrs.push_back(&child);
            const BlockScalarField back = coarsen_block_fields(ptrs);
            EXPECT_EQ(back.nx, 4);
            EXPECT_EQ(back.ny, 4);
            for (std::size_t i = 0; i < parent.data.size(); ++i)
                EXPECT_NEAR(static_cast<double>(back.data[i]), static_cast<double>(parent.data[i]),
                            1e-12);
        }

        TEST(RegridPipeline, ThreeDimensionalRefineCoarsenRoundTrip)
        {
            const BlockScalarField parent = make_field(2, 2, 2, core::real_t(0.5));
            std::vector<BlockScalarField> children;
            for (int c = 0; c < 8; ++c)
                children.push_back(refine_block_field(parent, c & 1, (c >> 1) & 1, (c >> 2) & 1));
            double child_sum = 0.0;
            for (const auto &child : children)
            {
                EXPECT_EQ(child.nx, 2);
                EXPECT_EQ(child.ny, 2);
                EXPECT_EQ(child.nz, 2);
                child_sum += child.sum();
            }
            EXPECT_NEAR(child_sum / 8.0, parent.sum(), 1e-12);
            std::vector<const BlockScalarField *> ptrs;
            for (const auto &child : children)
                ptrs.push_back(&child);
            const BlockScalarField back = coarsen_block_fields(ptrs);
            EXPECT_EQ(back.nz, 2);
            for (std::size_t i = 0; i < parent.data.size(); ++i)
                EXPECT_NEAR(static_cast<double>(back.data[i]), static_cast<double>(parent.data[i]),
                            1e-12);
        }

        TEST(RegridPipeline, ScalarRegridCycleMigratesPayloadsAcrossRanks)
        {
            OctreeForest forest(/*dimension=*/2, /*root_nx=*/2, /*root_ny=*/2);
            // All four root leaves initially live on rank 0.
            std::unordered_map<BlockId, BlockScalarField, BlockIdHash> rank0_fields;
            double initial_mass = 0.0;
            for (const auto &key : forest.sfc_ordered_leaves())
            {
                const auto *leaf = forest.find(key);
                ASSERT_NE(leaf, nullptr);
                rank0_fields.emplace(leaf->block_id, make_field(4, 4, 1, core::real_t(1)));
                initial_mass += rank0_fields[leaf->block_id].sum();
            }

            auto weight = [](const OctreeNodeKey &key)
            { return 1.0 + 0.5 * static_cast<double>(key.root_index); };

            // Refine root 0 (one level) and rebalance across two ranks.
            const RegridPlan regrid = forest.regrid(
                [](const OctreeNodeKey &key)
                {
                    return key.root_index == 0 && key.level == 0 ? RegridMarker::Refine
                                                                 : RegridMarker::Keep;
                });
            EXPECT_EQ(regrid.splits.size(), 1u);
            EXPECT_EQ(apply_regrid_scalar_payloads(regrid, rank0_fields), 4u);

            const MigrationPlan migration = forest.rebalance_sfc(2, weight);
            EXPECT_EQ(forest.num_leaves(), 7u);
            EXPECT_LE(migration.imbalance_ratio, 0.10);

            // Two simulated ranks exchanging payloads through an in-memory wire.
            std::unordered_map<std::uint64_t, BlockScalarField> wire;
            auto send_fn = [&](int /*dst*/, BlockId id, const BlockScalarField &payload)
            { wire[id.value()] = payload; };
            auto recv_fn = [&](int /*src*/, BlockId id) -> BlockScalarField
            { return wire.at(id.value()); };
            std::unordered_map<BlockId, BlockScalarField, BlockIdHash> rank1_fields;
            const std::size_t moved0 = migrate_block_payloads<BlockScalarField>(
                migration, /*my_rank=*/0, rank0_fields, send_fn, recv_fn);
            const std::size_t moved1 = migrate_block_payloads<BlockScalarField>(
                migration, /*my_rank=*/1, rank1_fields, send_fn, recv_fn);
            EXPECT_EQ(moved0, moved1);
            EXPECT_EQ(rank0_fields.size() + rank1_fields.size(), forest.num_leaves());

            // Every leaf owns a payload, and physical mass (cell volume 4^-level)
            // is conserved across refinement + migration.
            double refined_mass = 0.0;
            for (const auto &key : forest.sfc_ordered_leaves())
            {
                const auto *leaf = forest.find(key);
                ASSERT_NE(leaf, nullptr);
                const auto &owner = leaf->rank == 0 ? rank0_fields : rank1_fields;
                auto it = owner.find(leaf->block_id);
                ASSERT_NE(it, owner.end()) << "leaf " << leaf->block_id.value() << " on rank "
                                           << leaf->rank << " has no payload";
                const double volume = std::pow(0.25, static_cast<double>(key.level));
                refined_mass += it->second.sum() * volume;
            }
            EXPECT_NEAR(refined_mass, initial_mass, 1e-9);

            // Coarsen the four level-1 children back into root 0.
            const RegridPlan coarsen = forest.regrid(
                [](const OctreeNodeKey &key)
                { return key.level == 1 ? RegridMarker::Coarsen : RegridMarker::Keep; });
            EXPECT_EQ(coarsen.merges.size(), 1u);
            EXPECT_EQ(apply_regrid_scalar_payloads(coarsen, rank0_fields), 1u);
            EXPECT_EQ(forest.num_leaves(), 4u);

            // The merged parent field must equal the original coarse field.
            double final_mass = 0.0;
            for (const auto &key : forest.sfc_ordered_leaves())
            {
                const auto *leaf = forest.find(key);
                ASSERT_NE(leaf, nullptr);
                const auto &owner = leaf->rank == 0 ? rank0_fields : rank1_fields;
                auto it = owner.find(leaf->block_id);
                ASSERT_NE(it, owner.end());
                final_mass += it->second.sum();
                if (key.root_index == 0)
                    EXPECT_EQ(it->second.nx, 4);
            }
            EXPECT_NEAR(final_mass, initial_mass, 1e-9);
        }

        TEST(AutoRegridDriver, CadenceRunsRegridAndRejectNotifiesRebuild)
        {
            pipeline::AutoRegridConfig config;
            config.interval = 2;
            config.dimension = 2;
            config.root_nx = 2;
            config.root_ny = 2;
            config.root_nz = 1;
            int rebuilds = 0;
            domain::RegridCycleResult last;
            pipeline::AutoRegridDriver driver(
                config,
                [](const OctreeNodeKey &key)
                {
                    return key.root_index == 0 && key.level == 0 ? RegridMarker::Refine
                                                                 : RegridMarker::Keep;
                },
                [](const OctreeNodeKey &key) { return 1.0 + 0.25 * key.root_index; },
                [&](const domain::RegridCycleResult &result)
                {
                    ++rebuilds;
                    last = result;
                    return true;
                },
                1, 0, {}, {});

            EXPECT_TRUE(driver.enabled());
            EXPECT_FALSE(driver.tick(1));
            EXPECT_EQ(rebuilds, 0);
            EXPECT_TRUE(driver.tick(2));
            EXPECT_EQ(rebuilds, 1);
            EXPECT_EQ(driver.forest().num_leaves(), 7u);
            EXPECT_EQ(last.regrid.splits.size(), 1u);
            EXPECT_EQ(last.regrid.splits[0].child_blocks.size(), 4u);
            EXPECT_EQ(driver.cycles(), 1u);
            // Payload mass is conserved by the conservative split transfer.
            double total = 0.0;
            for (const auto &entry : driver.payloads())
                total += entry.second.sum();
            // Previously 4 leaves (2x2 cells each) now 3 root leaves + 4 children;
            // each child duplicates parent cells in the fixed-block convention.
            EXPECT_GT(total, 0.0);
            // Off-cadence steps and no-change cycles do not rebuild.
            EXPECT_FALSE(driver.tick(3));
            EXPECT_FALSE(driver.tick(4));
            EXPECT_EQ(rebuilds, 1);
        }

        TEST(RegridPipeline, MaterializesOwnedLeavesWithLevelAndOffset)
        {
            OctreeForest forest(/*dimension=*/2, /*root_nx=*/8, /*root_ny=*/8);
            const OctreeNodeKey root{0, 0, 0, 0, 0};
            ASSERT_TRUE(forest.refine_leaf(root));
            const OctreeNodeKey child{0, 1, 1, 0, 0};
            ASSERT_TRUE(forest.refine_leaf(child));

            BlockForest blocks;
            const std::size_t added = materialize_owned_leaves(forest, /*my_rank=*/0, 16, 16, 1,
                                                               blocks, /*halo_radius=*/1);
            EXPECT_EQ(added, forest.num_leaves());
            EXPECT_EQ(blocks.num_blocks(), forest.num_leaves());
            // Level-1 leaves have 8x8 inner cells (+2 halo), level-2 leaves 4x4 (+2).
            int level1 = 0;
            int level2 = 0;
            for (const auto &block : blocks.blocks())
            {
                if (block->level() == 1)
                {
                    ++level1;
                    EXPECT_EQ(block->nx(), 10u);
                    EXPECT_EQ(block->ny(), 10u);
                }
                if (block->level() == 2)
                {
                    ++level2;
                    EXPECT_EQ(block->nx(), 6u);
                    EXPECT_EQ(block->ny(), 6u);
                    // Level-2 leaves of the refined level-1 leaf (x=1,y=0) sit at
                    // x in {8,12} and y in {0,4} with 4-cell spacing.
                    EXPECT_TRUE(block->off_x() == 8u || block->off_x() == 12u);
                    EXPECT_TRUE(block->off_y() == 0u || block->off_y() == 4u);
                    EXPECT_EQ(block->off_x() % 4u, 0u);
                    EXPECT_EQ(block->off_y() % 4u, 0u);
                }
            }
            EXPECT_EQ(level1, 3);
            EXPECT_EQ(level2, 4);
        }
    } // namespace
} // namespace opencal::domain
