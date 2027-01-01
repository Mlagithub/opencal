#include <OpenCAL/domain/block_forest.hpp>
#include <OpenCAL/domain/octree_forest.hpp>

#include <gtest/gtest.h>

#include <cstdint>

namespace opencal::domain
{
    namespace
    {
        TEST(OctreeForest, FourLevelNestedRefinementEnforcesTwoToOneBalance)
        {
            OctreeForest forest(3, 2, 1, 1);
            ASSERT_EQ(forest.num_leaves(), 2u);
            ASSERT_TRUE(forest.is_balanced_2to1());

            // Refine along the +X face of root 0 (touching root 1 at level 0)
            // down to level 4, forcing a real multi-level 2:1 balance cascade.
            OctreeNodeKey key{0, 0, 0, 0, 0};
            for (int lvl = 0; lvl < 4; ++lvl)
            {
                ASSERT_TRUE(forest.refine_leaf(key));
                key = key.child(1, 3);
            }
            EXPECT_EQ(forest.max_level(), 4);
            EXPECT_FALSE(forest.is_balanced_2to1());

            const std::size_t cascade_splits = forest.balance_2to1();
            EXPECT_GT(cascade_splits, 0u);
            EXPECT_TRUE(forest.is_balanced_2to1());
            EXPECT_EQ(forest.max_level(), 4);
        }

        TEST(OctreeForest, ResolvesSameCoarserFinerAndPeriodicNeighbors)
        {
            OctreeForest forest(2, 2, 1, 1, /*periodic_x=*/true, /*periodic_y=*/false);
            const OctreeNodeKey root0{0, 0, 0, 0, 0};
            const OctreeNodeKey root1{1, 0, 0, 0, 0};

            // Periodic wrap across root blocks at level 0.
            auto wrap = forest.resolve_face_neighbor(root0, core::FaceDirection::XNeg);
            EXPECT_EQ(wrap.kind, OctreeNeighborKind::SameLevel);
            ASSERT_EQ(wrap.neighbors.size(), 1u);
            EXPECT_EQ(wrap.neighbors[0], root1);

            // Refine root 1 into 4 quadrants: root0->XPos sees 2 finer children.
            ASSERT_TRUE(forest.refine_leaf(root1));
            auto c2f = forest.resolve_face_neighbor(root0, core::FaceDirection::XPos);
            EXPECT_EQ(c2f.kind, OctreeNeighborKind::CoarserToFiner);
            EXPECT_EQ(c2f.neighbors.size(), 2u);

            // Finer child on left face of root1 sees root0 as FinerToCoarser.
            const OctreeNodeKey child0 = root1.child(0, 2);
            auto f2c = forest.resolve_face_neighbor(child0, core::FaceDirection::XNeg);
            EXPECT_EQ(f2c.kind, OctreeNeighborKind::FinerToCoarser);
            ASSERT_EQ(f2c.neighbors.size(), 1u);
            EXPECT_EQ(f2c.neighbors[0], root0);

            // Non-periodic Y face reports Boundary.
            auto bnd = forest.resolve_face_neighbor(root0, core::FaceDirection::YNeg);
            EXPECT_EQ(bnd.kind, OctreeNeighborKind::Boundary);
            EXPECT_TRUE(bnd.neighbors.empty());
        }

        TEST(OctreeForest, RegridAppliesSplitsMergesAndPreservesBalance)
        {
            OctreeForest forest(2, 2, 2);
            // Refine root 0 to level 2.
            const RegridPlan p1 = forest.regrid(
                [](const OctreeNodeKey &k)
                { return k.root_index == 0 ? RegridMarker::Refine : RegridMarker::Keep; });
            EXPECT_EQ(p1.splits.size(), 1u);
            EXPECT_TRUE(forest.is_balanced_2to1());

            const RegridPlan p2 = forest.regrid(
                [](const OctreeNodeKey &k)
                {
                    return (k.root_index == 0 && k.level == 1 && k.x == 0 && k.y == 0)
                               ? RegridMarker::Refine
                               : RegridMarker::Keep;
                });
            EXPECT_EQ(p2.splits.size(), 1u);
            EXPECT_TRUE(forest.is_balanced_2to1());

            // Coarsen all level-2 siblings back to level 1.
            const RegridPlan p3 = forest.regrid(
                [](const OctreeNodeKey &k)
                { return k.level == 2 ? RegridMarker::Coarsen : RegridMarker::Keep; });
            EXPECT_EQ(p3.merges.size(), 1u);
            EXPECT_TRUE(forest.is_balanced_2to1());
            EXPECT_EQ(forest.max_level(), 1);
        }

        TEST(OctreeForest, SfcRebalanceProducesLowImbalanceAndMonotoneOrder)
        {
            OctreeForest forest(3, 2, 2, 2);
            // Refine half the roots to create non-uniform leaf counts and weights.
            for (std::uint32_t r = 0; r < 4; ++r)
                ASSERT_TRUE(forest.refine_leaf(OctreeNodeKey{r, 0, 0, 0, 0}));
            forest.balance_2to1();

            const auto ordered = forest.sfc_ordered_leaves();
            ASSERT_EQ(ordered.size(), forest.num_leaves());
            for (std::size_t i = 1; i < ordered.size(); ++i)
                EXPECT_LE(ordered[i - 1].morton_code(), ordered[i].morton_code());

            // Non-uniform weights across 4 ranks: expect imbalance < 10%.
            auto non_uniform_weight = [](const OctreeNodeKey &k)
            { return k.level == 0 ? 1.0 : 2.0; };
            const auto plan = forest.rebalance_sfc(4, non_uniform_weight);
            EXPECT_EQ(plan.rank_loads.size(), 4u);
            EXPECT_LT(plan.imbalance_ratio, 0.10);
            EXPECT_FALSE(plan.moves.empty());

            // Second rebalance with identical weights yields zero migrations.
            const auto stable = forest.rebalance_sfc(4, non_uniform_weight);
            EXPECT_TRUE(stable.moves.empty());
        }

        TEST(BlockForestIndex, SupportsO1LookupAndRemoval)
        {
            BlockForest forest;
            forest.add_block(10, 4, 4, 4, 1);
            forest.add_block(20, 4, 4, 4, 1);
            forest.add_block(30, 4, 4, 4, 1);

            ASSERT_NE(forest.get_block(10), nullptr);
            ASSERT_NE(forest.get_block(20), nullptr);
            ASSERT_NE(forest.get_block(30), nullptr);
            EXPECT_EQ(forest.get_block(99), nullptr);

            EXPECT_TRUE(forest.remove_block(20));
            EXPECT_EQ(forest.num_blocks(), 2u);
            EXPECT_EQ(forest.get_block(20), nullptr);
            ASSERT_NE(forest.get_block(10), nullptr);
            ASSERT_NE(forest.get_block(30), nullptr);
            EXPECT_FALSE(forest.remove_block(20));
        }

        TEST(OctreeForest, MigratesBlockPayloadsAccordingToSfcPlan)
        {
            OctreeForest forest(/*dimension=*/2, /*root_nx=*/4, /*root_ny=*/4);
            const auto plan = forest.rebalance_sfc(2, [](const OctreeNodeKey &) { return 1.0; });
            ASSERT_FALSE(plan.moves.empty());

            // Simulate two ranks using in-memory P2P queues.
            std::unordered_map<BlockId, std::vector<double>, BlockIdHash> rank0;
            std::unordered_map<BlockId, std::vector<double>, BlockIdHash> rank1;
            std::unordered_map<std::uint64_t, std::vector<double>> wire;

            for (const auto &key : forest.sfc_ordered_leaves())
            {
                const auto *leaf = forest.find(key);
                ASSERT_NE(leaf, nullptr);
                // All leaves initially lived on rank 0 before rebalance.
                rank0.emplace(
                    leaf->block_id,
                    std::vector<double>{static_cast<double>(leaf->block_id.value()), 42.0});
            }

            auto send_fn = [&](int /*dst*/, BlockId id, const std::vector<double> &payload)
            { wire[id.value()] = payload; };
            auto recv_fn = [&](int /*src*/, BlockId id) -> std::vector<double>
            { return wire.at(id.value()); };

            const std::size_t sent =
                migrate_block_payloads<std::vector<double>>(plan, 0, rank0, send_fn, recv_fn);
            const std::size_t recvd =
                migrate_block_payloads<std::vector<double>>(plan, 1, rank1, send_fn, recv_fn);
            EXPECT_EQ(sent, recvd);
            EXPECT_EQ(rank0.size() + rank1.size(), forest.num_leaves());
            for (const auto &[id, payload] : rank1)
            {
                EXPECT_DOUBLE_EQ(payload[0], static_cast<double>(id.value()));
                EXPECT_DOUBLE_EQ(payload[1], 42.0);
            }
        }

        TEST(OctreeForest, MaterializesLeavesWithLevelMetadata)
        {
            OctreeForest forest(3, 1, 1, 1);
            const OctreeNodeKey root{0, 0, 0, 0, 0};
            forest.refine_leaf(root);
            const auto c0 = root.child(0, 3);
            ASSERT_TRUE(forest.refine_leaf(c0));

            int max_level = 0;
            std::size_t volume = 0;
            std::size_t level1 = 0;
            std::size_t level2 = 0;
            std::size_t count = materialize_octree_leaves(
                forest, 16, 16, 16,
                [&](BlockId /*id*/, int level, int ox, int oy, int oz, int nx, int ny, int nz)
                {
                    max_level = std::max(max_level, level);
                    volume += static_cast<std::size_t>(nx) * ny * nz;
                    // Leaf cell size halves per level; origins align to it.
                    const int expected = 16 >> level;
                    EXPECT_EQ(nx, expected);
                    EXPECT_EQ(ny, expected);
                    EXPECT_EQ(nz, expected);
                    EXPECT_EQ(ox % expected, 0);
                    EXPECT_EQ(oy % expected, 0);
                    EXPECT_EQ(oz % expected, 0);
                    EXPECT_GE(ox, 0);
                    EXPECT_LT(ox, 16);
                    EXPECT_GE(oy, 0);
                    EXPECT_LT(oy, 16);
                    EXPECT_GE(oz, 0);
                    EXPECT_LT(oz, 16);
                    if (level == 1)
                        ++level1;
                    if (level == 2)
                        ++level2;
                });
            EXPECT_EQ(count, forest.num_leaves());
            EXPECT_EQ(max_level, 2);
            EXPECT_EQ(level1, 7u);
            EXPECT_EQ(level2, 8u);
            // Leaves tile the root block exactly: no overlap, no gap.
            EXPECT_EQ(volume, 16u * 16u * 16u);
        }
    } // namespace
} // namespace opencal::domain
