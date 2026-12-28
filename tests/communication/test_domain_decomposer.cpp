// ============================================================================
//  test_domain_decomposer.cpp — Unit tests for decomposition and halo metadata
// ============================================================================

#include <OpenCAL/domain/block_forest.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/decomposition/greedy_balancer.hpp>
#include <OpenCAL/decomposition/metis_balancer.hpp>
#include <OpenCAL/decomposition/morton_balancer.hpp>

// Undefine conflicting assertor macros so gtest can define them cleanly
#undef ASSERT_EQ
#undef ASSERT_NE
#undef ASSERT_LT
#undef ASSERT_LE
#undef ASSERT_GT
#undef ASSERT_GE
#undef ASSERT_NEAR

#include <gtest/gtest.h>

#include <algorithm>
#include <set>
#include <stdexcept>
#include <vector>

using namespace opencal;

// ============================================================================
//  DomainDecomposer
// ============================================================================

TEST(DomainDecomposer, GenerateUniform1D)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {4, 1, 1};
    spec.halo_radius = 1;

    auto forest = domain::DomainDecomposer::generate_uniform(
        /*global_Nx=*/100, /*global_Ny=*/10, /*global_Nz=*/10, spec);

    EXPECT_EQ(forest.num_blocks(), 4);

    // Block 0: offset_x=0,  inner ≈ 25
    EXPECT_EQ(forest.global_offset(0).x, 0);
    // Block 3: last block
    EXPECT_EQ(forest.global_offset(3).y, 0);
    EXPECT_EQ(forest.global_offset(3).z, 0);

    // +X neighbour of block 0 should be block 1, -X neighbour of block 1 → 0
    EXPECT_EQ(forest.get_neighbor_block(0, 1), 1);   // dir 1 = (+1,0,0)
    EXPECT_EQ(forest.get_neighbor_block(1, 2), 0);   // dir 2 = (-1,0,0)

    // Domain boundary
    EXPECT_EQ(forest.get_neighbor_block(0, 2), static_cast<core::Index>(-1));
    EXPECT_EQ(forest.get_neighbor_block(3, 1), static_cast<core::Index>(-1));
}

TEST(DomainDecomposer, TwoDRectangular1DDecomp)
{
    // 2D domain (Nz=1), 1D decomposition (X only): halo in X only.
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;

    auto forest = domain::DomainDecomposer::generate_uniform(
        /*Nx=*/101, /*Ny=*/101, /*Nz=*/1, spec);

    ASSERT_EQ(forest.num_blocks(), 2);
    {
        auto& blocks = forest.blocks();
        // Block 0: inner_Nx ≈ 51, Ny=101, Nz=1, halo_x=1, halo_y=0, halo_z=0
        EXPECT_EQ(blocks[0]->nx(), 53);   // 51 + 2
        EXPECT_EQ(blocks[0]->ny(), 101);  // no Y halo
        EXPECT_EQ(blocks[0]->nz(), 1);    // no Z halo
        EXPECT_EQ(blocks[0]->halo_x(), 1);
        EXPECT_EQ(blocks[0]->halo_y(), 0);
        EXPECT_EQ(blocks[0]->halo_z(), 0);
        EXPECT_EQ(blocks[0]->inner_x_begin(), 1);
        EXPECT_EQ(blocks[0]->inner_x_end(), 52);   // 53 - 1
        EXPECT_EQ(blocks[0]->inner_y_begin(), 0);
        EXPECT_EQ(blocks[0]->inner_y_end(), 101);  // full range (halo_y=0)
    }
}

TEST(DomainDecomposer, GenerateUniform2D)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 3, 1};
    spec.halo_radius = 1;

    auto forest = domain::DomainDecomposer::generate_uniform(
        60, 30, 10, spec);

    EXPECT_EQ(forest.num_blocks(), 6);

    // Block 0 → block 1 (+X)
    EXPECT_EQ(forest.get_neighbor_block(0, 1), 1);

    // Block 0 → block 2 (+Y, dir 3)
    EXPECT_EQ(forest.get_neighbor_block(0, 3), 2);
}

TEST(DomainDecomposer, ThrowsOnInvalidSpec)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {0, 1, 1};  // invalid Bx
    EXPECT_THROW(
        domain::DomainDecomposer::generate_uniform(100, 10, 10, spec),
        std::exception);
}

// ============================================================================
//  BlockForest::fluid_node_counts — 全局场与块局部布局的对齐
// ============================================================================

TEST(BlockForest, FluidNodeCountsAlignGlobalFlagsWithBlockOffsets)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    auto forest = domain::DomainDecomposer::generate_uniform(10, 4, 4, spec);

    GridSpec gs;
    gs.Nx = 10;
    gs.Ny = 4;
    gs.Nz = 4;
    forest.set_global_grid(gs);

    // 右半（全局 x >= 5）整块固体：第二块的流体数必须是 0。
    // 若权重按块局部下标去读全局场，这里会得到满额，而不是 0。
    domain::FlagField flags(gs.num_nodes());
    for (core::Index z = 0; z < gs.Nz; ++z)
        for (core::Index y = 0; y < gs.Ny; ++y)
            for (core::Index x = 5; x < gs.Nx; ++x)
                flags.set_flag(x + gs.Nx * (y + gs.Ny * z),
                               NodeFlag::SOLID_BOUNCE_BACK);

    const auto counts = forest.fluid_node_counts(flags);
    ASSERT_EQ(counts.size(), 2u);
    EXPECT_EQ(counts[0], 5 * 4 * 4);
    EXPECT_EQ(counts[1], 0);
}

// ============================================================================
//  GreedyBalancer
// ============================================================================

TEST(GreedyBalancer, Assign4Blocks2Ranks)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {4, 1, 1};
    auto forest = domain::DomainDecomposer::generate_uniform(100, 10, 10, spec);

    decomposition::GreedyBalancer balancer;
    auto mapping = balancer.assign(forest, 2, {});

    EXPECT_EQ(mapping.size(), 2);
    EXPECT_EQ(mapping[0].size() + mapping[1].size(), 4);

    // Each rank should get exactly 2 blocks (all blocks are identical size)
    EXPECT_EQ(mapping[0].size(), 2);
    EXPECT_EQ(mapping[1].size(), 2);
}

TEST(GreedyBalancer, AllBlocksToOneRank)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {3, 1, 1};
    auto forest = domain::DomainDecomposer::generate_uniform(30, 10, 10, spec);

    decomposition::GreedyBalancer balancer;
    auto mapping = balancer.assign(forest, 1, {});

    EXPECT_EQ(mapping.size(), 1);
    EXPECT_EQ(mapping[0].size(), 3);
}

// ============================================================================
//  MortonBalancer
// ============================================================================

TEST(MortonBalancer, Assign4Blocks2Ranks_SpatialLocality)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {4, 1, 1};
    auto forest = domain::DomainDecomposer::generate_uniform(100, 10, 10, spec);

    decomposition::MortonBalancer balancer;
    auto mapping = balancer.assign(forest, 2, {});

    EXPECT_EQ(mapping.size(), 2);
    EXPECT_EQ(mapping[0].size() + mapping[1].size(), 4);

    // Morton should assign spatially contiguous blocks to the same rank
    // Rank 0 should get {0, 1}, Rank 1 should get {2, 3}
    std::set<core::Index> r0(mapping[0].begin(), mapping[0].end());
    std::set<core::Index> r1(mapping[1].begin(), mapping[1].end());

    // Check spatial contiguity: {0,1} and {2,3}
    EXPECT_TRUE((r0 == std::set<core::Index>{0, 1} &&
                 r1 == std::set<core::Index>{2, 3}) ||
                (r0 == std::set<core::Index>{2, 3} &&
                 r1 == std::set<core::Index>{0, 1}));
}

// ============================================================================
//  MetisBalancer
// ============================================================================

namespace
{
    void expect_valid_assignment(const domain::BlockForest &forest,
                                 const std::vector<std::vector<core::Index>> &rank_to_blocks,
                                 int rank_count)
    {
        ASSERT_EQ(rank_to_blocks.size(), static_cast<std::size_t>(rank_count));
        std::vector<int> owner(forest.num_blocks(), -1);
        for (std::size_t rank = 0; rank < rank_to_blocks.size(); ++rank)
        {
            for (core::Index block_id : rank_to_blocks[rank])
            {
                ASSERT_LT(block_id, forest.num_blocks());
                EXPECT_EQ(owner[block_id], -1) << "block " << block_id << " assigned twice";
                owner[block_id] = static_cast<int>(rank);
            }
        }
        for (std::size_t block_id = 0; block_id < forest.num_blocks(); ++block_id)
        {
            EXPECT_NE(owner[block_id], -1) << "block " << block_id << " was not assigned";
        }
    }
} // namespace

TEST(MetisBalancer, AssignsSyntheticGridAndIsDeterministic)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {4, 4, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(8, 8, 1, spec);

    decomposition::MetisBalancer balancer;
    const auto first = balancer.assign(forest, 4, {});
    const auto second = balancer.assign(forest, 4, {});

    expect_valid_assignment(forest, first, 4);
    EXPECT_EQ(first, second);

    const auto quality = balancer.measure_quality(forest, first, {});
    EXPECT_EQ(quality.block_count, 16u);
    EXPECT_EQ(quality.rank_count, 4);
    EXPECT_EQ(quality.total_weight, 16u);
    EXPECT_EQ(quality.min_rank_block_count, 4u);
    EXPECT_EQ(quality.max_rank_block_count, 4u);
    EXPECT_EQ(quality.min_rank_weight, 4u);
    EXPECT_EQ(quality.max_rank_weight, 4u);
    EXPECT_DOUBLE_EQ(quality.weight_imbalance, 0.0);
}

TEST(MetisBalancer, BalancesWeightedBlocks)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {4, 2, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(8, 4, 1, spec);

    decomposition::BlockWeights weights = {1, 1, 1, 1, 2, 2, 2, 2};
    decomposition::MetisBalancer balancer;
    const auto first = balancer.assign(forest, 2, weights);
    const auto second = balancer.assign(forest, 2, weights);

    expect_valid_assignment(forest, first, 2);
    EXPECT_EQ(first, second);

    const auto quality = balancer.measure_quality(forest, first, weights);
    EXPECT_EQ(quality.total_weight, 12u);
    EXPECT_EQ(quality.min_rank_weight, 6u);
    EXPECT_EQ(quality.max_rank_weight, 6u);
    EXPECT_DOUBLE_EQ(quality.weight_imbalance, 0.0);
}

TEST(MetisBalancer, CountsFaceEdgeAndCornerCommunication)
{
    decomposition::MetisBalancer balancer;

    domain::BlockDecompositionSpec spec_2d;
    spec_2d.blocks = {2, 2, 1};
    spec_2d.halo_radius = 1;
    auto forest_2d = domain::DomainDecomposer::generate_uniform(4, 4, 1, spec_2d);
    const std::vector<std::vector<core::Index>> split_rows = {{0, 1}, {2, 3}};
    const auto quality_2d = balancer.measure_quality(forest_2d, split_rows, {});
    EXPECT_EQ(quality_2d.cut_edge_count, 4u);
    EXPECT_EQ(quality_2d.cut_edge_weight, 6u);

    domain::BlockDecompositionSpec spec_3d;
    spec_3d.blocks = {2, 2, 2};
    spec_3d.halo_radius = 1;
    auto forest_3d = domain::DomainDecomposer::generate_uniform(4, 4, 4, spec_3d);
    const std::vector<std::vector<core::Index>> split_z = {{0, 1, 2, 3}, {4, 5, 6, 7}};
    const auto quality_3d = balancer.measure_quality(forest_3d, split_z, {});
    EXPECT_EQ(quality_3d.cut_edge_count, 16u);
    EXPECT_EQ(quality_3d.cut_edge_weight, 36u);
}

TEST(MetisBalancer, UsesHeuristicFallbackWhenMetisIsDisabled)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {4, 4, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(8, 8, 1, spec);

    decomposition::MetisBalancer balancer;
#ifndef OPENCAL_USE_METIS
    EXPECT_FALSE(decomposition::MetisBalancer::metis_compiled());
    EXPECT_EQ(balancer.assign(forest, 4, {}), balancer.assign_heuristic(forest, 4, {}));
#else
    EXPECT_TRUE(decomposition::MetisBalancer::metis_compiled());
#endif
}

#ifdef OPENCAL_USE_METIS
TEST(MetisBalancer, MetisCutWeightIsNotWorseThanHeuristic)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {8, 8, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(16, 16, 1, spec);

    decomposition::MetisBalancer balancer;
    const auto metis_mapping = balancer.assign(forest, 4, {});
    const auto heuristic_mapping = balancer.assign_heuristic(forest, 4, {});
    const auto metis_quality = balancer.measure_quality(forest, metis_mapping, {});
    const auto heuristic_quality = balancer.measure_quality(forest, heuristic_mapping, {});

    expect_valid_assignment(forest, metis_mapping, 4);
    EXPECT_LE(metis_quality.cut_edge_weight, heuristic_quality.cut_edge_weight);
    EXPECT_LE(metis_quality.weight_imbalance, heuristic_quality.weight_imbalance + 1e-12);
}
#endif

// ============================================================================
//  HaloTopologyBuilder
// ============================================================================

TEST(HaloTopologyBuilder, Build1DTwoBlocks)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(20, 10, 10, spec);

    // Assign block 0 → rank 0, block 1 → rank 1 (cross-rank boundary)
    std::vector<std::vector<core::Index>> rank_to_blocks = {
        {0}, {1}
    };

    auto infos = communication::HaloTopologyBuilder::build(forest, rank_to_blocks, LatticeTag::D3Q27);

    ASSERT_EQ(infos.size(), 2);

    // Block 0 should have a +X halo to rank 1
    auto& info0 = infos[0];
    EXPECT_EQ(info0.block_id(), 0);
    EXPECT_EQ(info0.owner_rank, 0);
    EXPECT_FALSE(info0.communication_halos.empty());

    // Find the +X direction halo
    auto it0 = info0.communication_halos.find(1);  // dir 1 = (+1,0,0)
    ASSERT_NE(it0, info0.communication_halos.end());
    EXPECT_EQ(it0->second.neighbor_block, domain::BlockId(1));
    EXPECT_EQ(it0->second.neighbor_rank, 1);
    EXPECT_EQ(it0->second.send_nodes.size(), it0->second.recv_nodes.size());

    // Block 1 should have a -X halo to rank 0
    auto& info1 = infos[1];
    auto it1 = info1.communication_halos.find(2);  // dir 2 = (-1,0,0)
    ASSERT_NE(it1, info1.communication_halos.end());
    EXPECT_EQ(it1->second.neighbor_block, domain::BlockId(0));
    EXPECT_EQ(it1->second.neighbor_rank, 0);
}

TEST(HaloTopologyBuilder, SameRankNoCommunication)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(20, 10, 10, spec);

    // Both blocks on same rank → no MPI communication needed
    std::vector<std::vector<core::Index>> rank_to_blocks = {
        {0, 1}
    };

    auto infos = communication::HaloTopologyBuilder::build(forest, rank_to_blocks, LatticeTag::D3Q27);

    ASSERT_EQ(infos.size(), 2);
    // Same rank → communication_halos should be empty
    EXPECT_TRUE(infos[0].communication_halos.empty());
    EXPECT_TRUE(infos[1].communication_halos.empty());
}

TEST(HaloTopologyBuilder, FaceNodeCount)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(20, 10, 10, spec);

    std::vector<std::vector<core::Index>> rank_to_blocks = {{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, rank_to_blocks, LatticeTag::D3Q27);

    auto it = infos[0].communication_halos.find(1);  // +X
    ASSERT_NE(it, infos[0].communication_halos.end());

    // Face area = Ny × Nz = (10+2halo) × (10+2halo) → inner Ny=10, Nz=10
    // Send layer is 1 node thick in X, covering full YZ face: 10 × 10 = 100
    EXPECT_EQ(it->second.send_nodes.size(), 10 * 10);
    EXPECT_EQ(it->second.recv_nodes.size(), 10 * 10);
}

// 拓扑节点表只对本地块生成：固定本 rank 的块数、把全局块数从 2 增到 8，
// 本 rank 枚举出的 send/recv 节点总数必须不变；不给 local_rank 时则随全局块数增长。
TEST(HaloTopologyBuilder, LocalRankEnumeratesOnlyOwnedBlocks)
{
    auto total_nodes = [](const std::vector<communication::MpiBlockInfo> &infos)
    {
        std::size_t total = 0;
        for (const auto &info : infos)
        {
            for (const auto &entry : info.communication_halos)
                total += entry.second.send_nodes.size() + entry.second.recv_nodes.size();
            for (const auto &entry : info.local_halos)
                total += entry.second.send_nodes.size() + entry.second.recv_nodes.size();
        }
        return total;
    };

    // 两个算例的块内尺寸相同（10×10×10）：rank 0 都只持有一个块，rank 1 持有其余块。
    domain::BlockDecompositionSpec two_blocks;
    two_blocks.blocks = {2, 1, 1};
    two_blocks.halo_radius = 1;
    auto forest_two = domain::DomainDecomposer::generate_uniform(20, 10, 10, two_blocks);

    domain::BlockDecompositionSpec eight_blocks;
    eight_blocks.blocks = {8, 1, 1};
    eight_blocks.halo_radius = 1;
    auto forest_eight = domain::DomainDecomposer::generate_uniform(80, 10, 10, eight_blocks);

    std::vector<std::vector<core::Index>> ranks_two = {{0}, {1}};
    std::vector<std::vector<core::Index>> ranks_eight = {{0}, {1, 2, 3, 4, 5, 6, 7}};

    const auto local_two =
        communication::HaloTopologyBuilder::build(forest_two, ranks_two, LatticeTag::D3Q27, 0);
    const auto local_eight =
        communication::HaloTopologyBuilder::build(forest_eight, ranks_eight, LatticeTag::D3Q27, 0);
    const auto full_eight =
        communication::HaloTopologyBuilder::build(forest_eight, ranks_eight, LatticeTag::D3Q27);

    ASSERT_EQ(local_eight.size(), 8u);
    EXPECT_EQ(total_nodes(local_two), total_nodes(local_eight));
    EXPECT_GT(total_nodes(local_two), 0u);
    EXPECT_LT(total_nodes(local_eight), total_nodes(full_eight));

    // 远端块保留几何与属主，只是没有节点表。
    for (std::size_t index = 1; index < local_eight.size(); ++index)
    {
        EXPECT_EQ(local_eight[index].owner_rank, 1);
        EXPECT_TRUE(local_eight[index].communication_halos.empty());
        EXPECT_TRUE(local_eight[index].local_halos.empty());
        // 块内区 10 格，两侧各 1 格 halo，块内存宽 12。
        EXPECT_EQ(local_eight[index].block.nx(), 12u);
        EXPECT_EQ(local_eight[index].block.inner_x_end() - local_eight[index].block.inner_x_begin(),
                  10u);
    }
    EXPECT_FALSE(local_eight[0].communication_halos.empty());
}

// ============================================================================
//  BlockForest global offsets
// ============================================================================

TEST(BlockForest, GlobalOffsets)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {3, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(30, 10, 10, spec);

    // Block 0 starts at global offset (0, 0, 0)
    EXPECT_EQ(forest.global_offset(0).x, 0);
    EXPECT_EQ(forest.global_offset(0).y, 0);
    EXPECT_EQ(forest.global_offset(0).z, 0);

    // Block 1 starts after block 0's inner_Nx
    auto off1 = forest.global_offset(1);
    EXPECT_GT(off1.x, 0);
}

// ============================================================================
//  MpiBlockInfo structure
// ============================================================================

TEST(MpiBlockInfo, DefaultConstruction)
{
    communication::MpiBlockInfo info;
    EXPECT_EQ(info.block_id(), 0);
    EXPECT_EQ(info.owner_rank, 0);
    EXPECT_TRUE(info.communication_halos.empty());
    EXPECT_FALSE(info.has_halo());
}

TEST(MpiBlockInfo, HasHaloDetectsDecomposedAxes)
{
    // No halos
    {
        communication::MpiBlockInfo info{domain::BlockDomain(0, 10, 10, 1, /*halo=*/0), 0, {}};
        EXPECT_FALSE(info.has_halo());
    }
    // X-decomposed only
    {
        constexpr int kExtent = 10;
        communication::MpiBlockInfo info{
            domain::BlockDomain(0, kExtent, kExtent, 1, /*hx=*/1, /*hy=*/0, /*hz=*/0), 0, {}};
        EXPECT_TRUE(info.has_halo());
    }
    // Y-decomposed only
    {
        communication::MpiBlockInfo info{
            domain::BlockDomain(0, 10, 10, 1, /*hx=*/0, /*hy=*/1, /*hz=*/0), 0, {}};
        EXPECT_TRUE(info.has_halo());
    }
}

TEST(DirectionalHalo, DefaultResolutionRatio)
{
    communication::MpiBlockInfo::DirectionalHalo halo;
    EXPECT_EQ(halo.resolution_ratio, 1);
    EXPECT_EQ(halo.resolution_denom, 1);  // same-resolution sentinel
    EXPECT_EQ(halo.neighbor_block, domain::BlockId{});
    EXPECT_EQ(halo.neighbor_rank, -1);
    EXPECT_TRUE(halo.send_nodes.empty());
    EXPECT_TRUE(halo.recv_nodes.empty());
}

// ============================================================================
//  HaloTopologyBuilder — lattice-aware Q parameter
// ============================================================================

TEST(HaloTopologyBuilder, RespectsLatticeQParameter)
{
    // 2-block 1D decomposition
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(20, 10, 10, spec);

    // Both blocks on different ranks
    std::vector<std::vector<core::Index>> rank_to_blocks = {{0}, {1}};

    // With Q=9 (D2Q9), we only get face-neighbour halos
    auto infos_q9 = communication::HaloTopologyBuilder::build(
        forest, rank_to_blocks, LatticeTag::D2Q9);

    ASSERT_EQ(infos_q9.size(), 2);
    // Block 0: only face/diagonal directions crossing X boundary should have halos.
    // For a 1D X-decomposition with D2Q9, +X (dir 1), Northeast (dir 5) and Southeast (dir 8) cross the rank boundary.
    EXPECT_EQ(infos_q9[0].communication_halos.size(), 3);
    EXPECT_NE(infos_q9[0].communication_halos.find(1),
              infos_q9[0].communication_halos.end());
    EXPECT_NE(infos_q9[0].communication_halos.find(5),
              infos_q9[0].communication_halos.end());
    EXPECT_NE(infos_q9[0].communication_halos.find(8),
              infos_q9[0].communication_halos.end());

    // With Q=27 (D3Q27), we also get edge and corner direction halos
    auto infos_q27 = communication::HaloTopologyBuilder::build(
        forest, rank_to_blocks, LatticeTag::D3Q27);

    ASSERT_EQ(infos_q27.size(), 2);
    // D3Q27 has 9 directions with non-zero X component crossing the boundary
    // (face +X, edges: +X±Y, +X±Z, corners: +X±Y±Z) = 1 + 4 + 4 = 9
    EXPECT_EQ(infos_q27[0].communication_halos.size(), 9);
    // +X face direction must be present
    EXPECT_NE(infos_q27[0].communication_halos.find(1),
              infos_q27[0].communication_halos.end());
}

TEST(HaloTopologyBuilder, PeriodicBlockWrapping)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    spec.per_x = true; // Enable wrapping along X

    auto forest = domain::DomainDecomposer::generate_uniform(20, 10, 10, spec);

    // Adjacent block 0 should have block 1 as neighbor in both +X (1) and -X (2) directions
    EXPECT_EQ(forest.get_neighbor_block(0, 1), 1);
    EXPECT_EQ(forest.get_neighbor_block(0, 2), 1); // Wraps around periodic X

    // Non-periodic direction Y/Z should remain unconnected (-1)
    EXPECT_EQ(forest.get_neighbor_block(0, 3), static_cast<core::Index>(-1)); // +Y
}

TEST(DomainDecomposer, FaceRoleDistinguishesPhysicalFromCommunication)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    spec.per_x = false;

    auto forest = domain::DomainDecomposer::generate_uniform(20, 10, 10, spec);
    const auto* b0 = forest.get_block(0);
    const auto* b1 = forest.get_block(1);
    ASSERT_TRUE(b0 != nullptr);
    ASSERT_TRUE(b1 != nullptr);

    // 分解轴：内部那一面是通信面，全局两端是物理面。
    EXPECT_FALSE(b0->is_communication_face(core::FaceDirection::XNeg));
    EXPECT_TRUE(b0->is_communication_face(core::FaceDirection::XPos));
    EXPECT_TRUE(b1->is_communication_face(core::FaceDirection::XNeg));
    EXPECT_FALSE(b1->is_communication_face(core::FaceDirection::XPos));

    // 未分解轴：没有 halo，也没有发送方，两侧都是物理面。
    EXPECT_FALSE(b0->is_communication_face(core::FaceDirection::YNeg));
    EXPECT_FALSE(b0->is_communication_face(core::FaceDirection::YPos));
}

TEST(DomainDecomposer, SingleBlockPeriodicAxisIsSelfMapped)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {1, 1, 1};
    spec.per_x = true;

    auto forest = domain::DomainDecomposer::generate_uniform(20, 10, 10, spec);

    // 周期轴只有一块时，方向离开本块后会从对侧回到同一块。必须记成自映射，
    // 否则“没有邻居块”既可能是物理面也可能是周期面，下游只能靠猜。
    EXPECT_EQ(forest.get_neighbor_block(0, 1), 0); // +X → 自己
    EXPECT_EQ(forest.get_neighbor_block(0, 2), 0); // -X → 自己
    EXPECT_EQ(forest.get_neighbor_block(0, 3),
              static_cast<core::Index>(-1)); // +Y 是物理面

    const auto* b = forest.get_block(0);
    ASSERT_TRUE(b != nullptr);
    EXPECT_TRUE(b->is_communication_face(core::FaceDirection::XNeg));
    EXPECT_TRUE(b->is_communication_face(core::FaceDirection::XPos));
    EXPECT_FALSE(b->is_communication_face(core::FaceDirection::YPos));
}

TEST(HaloTopologyBuilder, DiagonalDirectionsIn2D)
{
    // 2×2 block decomposition — tests edge/corner halo detection
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 1};

    
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(20, 20, 10, spec);

    // Block 0 (lower-left) neighbours: +X=1, +Y=2
    // All 4 blocks on different ranks
    std::vector<std::vector<core::Index>> rank_to_blocks = {
        {0}, {1}, {2}, {3}
    };

    auto infos = communication::HaloTopologyBuilder::build(forest, rank_to_blocks, LatticeTag::D3Q27);

    ASSERT_EQ(infos.size(), 4);

    // Block 0: should have halos with block 1 (+X), block 2 (+Y),
    // and block 3 (diagonal +X+Y)
    auto& info0 = infos[0];
    EXPECT_GE(info0.communication_halos.size(), 3);  // at least face + edge halos

    // Check that the diagonal direction (+1,+1,0 = dir 7) reaches block 3
    auto diag_it = info0.communication_halos.find(7);
    if (diag_it != info0.communication_halos.end()) {
        EXPECT_EQ(diag_it->second.neighbor_block, domain::BlockId(3));
    }

    // Verify send/recv node counts match for all halos
    for (auto& info : infos) {
        for (auto& [dir, halo] : info.communication_halos) {
            EXPECT_EQ(halo.send_nodes.size(), halo.recv_nodes.size())
                << "Mismatch for block " << info.block_id()
                << " dir " << dir;
            EXPECT_GT(halo.send_nodes.size(), 0)
                << "Empty send_nodes for block " << info.block_id()
                << " dir " << dir;
        }
    }
}

// ============================================================================
//  DomainDecomposer — edge cases
// ============================================================================

TEST(DomainDecomposer, SingleBlockNoDecomposition)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {1, 1, 1};
    spec.halo_radius = 1;

    auto forest = domain::DomainDecomposer::generate_uniform(50, 50, 50, spec);

    EXPECT_EQ(forest.num_blocks(), 1);
    // Single block: no neighbours in any direction
    EXPECT_EQ(forest.get_neighbor_block(0, 1), static_cast<core::Index>(-1));
    EXPECT_EQ(forest.get_neighbor_block(0, 2), static_cast<core::Index>(-1));

    auto& blocks = forest.blocks();
    // No decomposition → no halo, grid size = global
    EXPECT_EQ(blocks[0]->nx(), 50);
    EXPECT_EQ(blocks[0]->halo_x(), 0);
    EXPECT_EQ(blocks[0]->halo_y(), 0);
    EXPECT_EQ(blocks[0]->halo_z(), 0);
}

TEST(DomainDecomposer, UnevenRemainderDistribution)
{
    // 100 / 3 = 33 rem 1 → block 0 gets 34, blocks 1,2 get 33
    domain::BlockDecompositionSpec spec;
    spec.blocks = {3, 1, 1};
    spec.halo_radius = 1;

    auto forest = domain::DomainDecomposer::generate_uniform(100, 10, 10, spec);

    ASSERT_EQ(forest.num_blocks(), 3);

    auto& blocks = forest.blocks();
    // Block 0: inner = 34, local = 36 (34 + 2*halo)
    EXPECT_EQ(blocks[0]->nx(), 36);
    // Block 1: inner = 33, local = 35
    EXPECT_EQ(blocks[1]->nx(), 35);
    // Block 2: inner = 33, local = 35
    EXPECT_EQ(blocks[2]->nx(), 35);

    // Global offsets should respect inner sizes
    EXPECT_EQ(forest.global_offset(0).x, 0);
    EXPECT_EQ(forest.global_offset(1).x, 34);
    EXPECT_EQ(forest.global_offset(2).x, 67);
}

// ============================================================================
//  GreedyBalancer — edge cases
// ============================================================================

TEST(GreedyBalancer, MoreBlocksThanRanks)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {6, 1, 1};
    auto forest = domain::DomainDecomposer::generate_uniform(60, 10, 10, spec);

    decomposition::GreedyBalancer balancer;
    auto mapping = balancer.assign(forest, 2, {});

    EXPECT_EQ(mapping.size(), 2);
    // 6 identical blocks → 3 each
    EXPECT_EQ(mapping[0].size(), 3);
    EXPECT_EQ(mapping[1].size(), 3);
}

// ============================================================================
//  MortonBalancer — spatial locality verification
// ============================================================================

TEST(MortonBalancer, SpatialContiguity2D)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {3, 3, 1};
    auto forest = domain::DomainDecomposer::generate_uniform(30, 30, 10, spec);

    decomposition::MortonBalancer balancer;
    auto mapping = balancer.assign(forest, 3, {});

    EXPECT_EQ(mapping.size(), 3);
    // All 9 blocks assigned
    size_t total = 0;
    for (auto& r : mapping) total += r.size();
    EXPECT_EQ(total, 9);

    // Each rank should get ~3 blocks
    for (auto& r : mapping) {
        EXPECT_GE(r.size(), 2);
        EXPECT_LE(r.size(), 4);
    }
}
