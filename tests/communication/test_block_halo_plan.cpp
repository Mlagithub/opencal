// ============================================================================
//  test_block_halo_plan.cpp — merged halo plan construction
// ============================================================================

#include <OpenCAL/communication/block_halo_plan.hpp>
#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/domain/decomposition_topology.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#undef ASSERT_EQ
#undef ASSERT_NE
#undef ASSERT_LT
#undef ASSERT_LE
#undef ASSERT_GT
#undef ASSERT_GE
#undef ASSERT_NEAR

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace
{
    using opencal::LatticeTag;
    using opencal::communication::BlockHaloPatch;
    using opencal::communication::BlockHaloPlan;
    using opencal::communication::MpiBlockInfo;
    using opencal::core::Index;
    using opencal::domain::BlockDomain;
    using opencal::domain::BlockId;
    using opencal::domain::DecompositionTopology;
    using opencal::domain::GridGeometry;

    std::unique_ptr<DecompositionTopology> make_topology(
        const std::vector<MpiBlockInfo> &all_infos, const std::vector<MpiBlockInfo> &local_infos,
        const GridGeometry &grid)
    {
        std::vector<BlockDomain> global_blocks;
        std::vector<int> owners;
        global_blocks.reserve(all_infos.size());
        owners.reserve(all_infos.size());
        for (const MpiBlockInfo &info : all_infos)
        {
            global_blocks.push_back(info.block);
            owners.push_back(info.owner_rank);
        }
        std::vector<BlockDomain> local_blocks;
        local_blocks.reserve(local_infos.size());
        for (const MpiBlockInfo &info : local_infos)
            local_blocks.push_back(info.block);
        return std::make_unique<DecompositionTopology>(
            DecompositionTopology::build(global_blocks, local_blocks, owners, grid));
    }

    std::vector<MpiBlockInfo> local_infos_for_rank(
        const std::vector<MpiBlockInfo> &all_infos,
        const std::vector<std::vector<Index>> &rank_to_blocks, int rank)
    {
        std::vector<MpiBlockInfo> local;
        for (const Index block_id : rank_to_blocks[static_cast<std::size_t>(rank)])
        {
            for (const MpiBlockInfo &info : all_infos)
            {
                if (info.block.block_id() == block_id)
                {
                    local.push_back(info);
                    break;
                }
            }
        }
        return local;
    }

    void expect_patch_equal(const BlockHaloPatch &lhs, const BlockHaloPatch &rhs)
    {
        EXPECT_EQ(lhs.source_block, rhs.source_block);
        EXPECT_EQ(lhs.destination_block, rhs.destination_block);
        EXPECT_EQ(lhs.neighbor_block.value(), rhs.neighbor_block.value());
        EXPECT_EQ(lhs.neighbor_rank, rhs.neighbor_rank);
        EXPECT_EQ(lhs.local, rhs.local);
        EXPECT_EQ(lhs.directions, rhs.directions);
        EXPECT_EQ(lhs.source_nodes, rhs.source_nodes);
        EXPECT_EQ(lhs.destination_nodes, rhs.destination_nodes);
        EXPECT_EQ(lhs.flow.x, rhs.flow.x);
        EXPECT_EQ(lhs.flow.y, rhs.flow.y);
        EXPECT_EQ(lhs.flow.z, rhs.flow.z);
    }

    void expect_plan_equal(const BlockHaloPlan &lhs, const BlockHaloPlan &rhs)
    {
        ASSERT_EQ(lhs.local_block_ids().size(), rhs.local_block_ids().size());
        for (std::size_t index = 0; index < lhs.local_block_ids().size(); ++index)
            EXPECT_EQ(lhs.local_block_ids()[index].value(), rhs.local_block_ids()[index].value());
        EXPECT_EQ(lhs.message_count(), rhs.message_count());
        EXPECT_EQ(lhs.local_copy_count(), rhs.local_copy_count());
        EXPECT_EQ(lhs.deduplicated_directions(), rhs.deduplicated_directions());
        EXPECT_EQ(lhs.skipped_self_halos(), rhs.skipped_self_halos());
        ASSERT_EQ(lhs.cross_rank_patches().size(), rhs.cross_rank_patches().size());
        for (std::size_t index = 0; index < lhs.cross_rank_patches().size(); ++index)
            expect_patch_equal(lhs.cross_rank_patches()[index], rhs.cross_rank_patches()[index]);
        ASSERT_EQ(lhs.local_copy_patches().size(), rhs.local_copy_patches().size());
        for (std::size_t index = 0; index < lhs.local_copy_patches().size(); ++index)
            expect_patch_equal(lhs.local_copy_patches()[index], rhs.local_copy_patches()[index]);
    }

    void expect_topology_matches_metadata(const opencal::domain::BlockDecompositionSpec &spec,
                                          Index nx, Index ny, Index nz,
                                          const std::vector<std::vector<Index>> &ranks,
                                          int local_rank, LatticeTag tag)
    {
        const auto forest = opencal::domain::DomainDecomposer::generate_uniform(nx, ny, nz, spec);
        const auto all_infos =
            opencal::communication::HaloTopologyBuilder::build(forest, ranks, tag);
        const auto local_infos = local_infos_for_rank(all_infos, ranks, local_rank);
        const GridGeometry grid(nx, ny, nz, spec.per_x, spec.per_y, spec.per_z);
        const auto topology = make_topology(all_infos, local_infos, grid);

        const BlockHaloPlan from_infos = BlockHaloPlan::from_block_infos(local_infos);
        const BlockHaloPlan from_topology = BlockHaloPlan::from_topology(*topology, tag);
        expect_plan_equal(from_infos, from_topology);
    }
} // namespace

TEST(BlockHaloPlan, TopologyCoversFaceEdgeAndCornerNeighbours)
{
    opencal::domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 2};
    spec.halo_radius = 1;
    const auto forest = opencal::domain::DomainDecomposer::generate_uniform(4, 4, 4, spec);
    const std::vector<std::vector<Index>> ranks{{0, 1, 2, 3, 4, 5, 6, 7}};
    const auto all_infos =
        opencal::communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    const GridGeometry grid(4, 4, 4);
    const auto topology = make_topology(all_infos, all_infos, grid);

    const BlockHaloPlan plan = BlockHaloPlan::from_topology(*topology, LatticeTag::D3Q27);
    EXPECT_EQ(plan.local_block_count(), 8u);
    EXPECT_EQ(plan.message_count(), 0u);
    EXPECT_EQ(plan.local_copy_count(), 56u);

    std::size_t face_patches = 0;
    std::size_t edge_patches = 0;
    std::size_t corner_patches = 0;
    for (const BlockHaloPatch &patch : plan.local_copy_patches())
    {
        ASSERT_EQ(patch.source_nodes.size(), patch.destination_nodes.size());
        if (patch.source_nodes.size() == 4)
            ++face_patches;
        else if (patch.source_nodes.size() == 2)
            ++edge_patches;
        else if (patch.source_nodes.size() == 1)
            ++corner_patches;
    }
    EXPECT_EQ(face_patches, 24u);
    EXPECT_EQ(edge_patches, 24u);
    EXPECT_EQ(corner_patches, 8u);
}

TEST(BlockHaloPlan, MergesDirectionsSharingInactiveAxes)
{
    opencal::domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    const auto forest = opencal::domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    const std::vector<std::vector<Index>> ranks{{0, 1}};
    const auto all_infos =
        opencal::communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    const GridGeometry grid(4, 2, 2);
    const auto topology = make_topology(all_infos, all_infos, grid);

    const BlockHaloPlan plan = BlockHaloPlan::from_topology(*topology, LatticeTag::D3Q27);
    EXPECT_EQ(plan.message_count(), 0u);
    EXPECT_EQ(plan.local_copy_count(), 2u);
    EXPECT_EQ(plan.deduplicated_directions(), 16u);
    for (const BlockHaloPatch &patch : plan.local_copy_patches())
    {
        EXPECT_EQ(patch.directions.size(), 9u);
        EXPECT_EQ(patch.source_nodes.size(), 4u);
    }
}

TEST(BlockHaloPlan, SkipsSelfWrappingPeriodicHalos)
{
    opencal::domain::BlockDecompositionSpec spec;
    spec.blocks = {1, 1, 1};
    spec.halo_radius = 1;
    spec.per_x = true;
    spec.per_y = true;
    const auto forest = opencal::domain::DomainDecomposer::generate_uniform(4, 4, 1, spec);
    const std::vector<std::vector<Index>> ranks{{0}};
    const auto all_infos =
        opencal::communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D2Q9);
    const GridGeometry grid(4, 4, 1, true, true, false);
    const auto topology = make_topology(all_infos, all_infos, grid);

    const BlockHaloPlan plan = BlockHaloPlan::from_topology(*topology, LatticeTag::D2Q9);
    EXPECT_EQ(plan.message_count(), 0u);
    EXPECT_EQ(plan.local_copy_count(), 0u);
    EXPECT_EQ(plan.skipped_self_halos(), 8u);
}

TEST(BlockHaloPlan, TopologyMatchesMetadataPlanAcrossDecompositions)
{
    opencal::domain::BlockDecompositionSpec blocks_2x2x2;
    blocks_2x2x2.blocks = {2, 2, 2};
    blocks_2x2x2.halo_radius = 1;
    expect_topology_matches_metadata(blocks_2x2x2, 4, 4, 4, {{0, 1, 2, 3, 4, 5, 6, 7}}, 0,
                                     LatticeTag::D3Q27);

    opencal::domain::BlockDecompositionSpec blocks_2x2x1;
    blocks_2x2x1.blocks = {2, 2, 1};
    blocks_2x2x1.halo_radius = 1;
    expect_topology_matches_metadata(blocks_2x2x1, 4, 4, 2, {{0}, {1, 2, 3}}, 0, LatticeTag::D3Q27);
    expect_topology_matches_metadata(blocks_2x2x1, 4, 4, 2, {{0, 2}, {1, 3}}, 1, LatticeTag::D3Q19);

    opencal::domain::BlockDecompositionSpec blocks_periodic;
    blocks_periodic.blocks = {2, 2, 1};
    blocks_periodic.halo_radius = 1;
    blocks_periodic.per_x = true;
    blocks_periodic.per_y = true;
    expect_topology_matches_metadata(blocks_periodic, 4, 4, 2, {{0}, {1}, {2}, {3}}, 3,
                                     LatticeTag::D3Q19);

    opencal::domain::BlockDecompositionSpec blocks_uneven;
    blocks_uneven.blocks = {2, 2, 2};
    blocks_uneven.halo_radius = 1;
    expect_topology_matches_metadata(
        blocks_uneven, 5, 3, 3, {{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}}, 5, LatticeTag::D3Q27);

    opencal::domain::BlockDecompositionSpec blocks_2d;
    blocks_2d.blocks = {2, 1, 1};
    blocks_2d.halo_radius = 1;
    expect_topology_matches_metadata(blocks_2d, 4, 2, 1, {{0}, {1}}, 1, LatticeTag::D2Q9);
}

TEST(BlockHaloPlan, AcceptsPowerOfTwoRefinementRatiosAndRejectsOthers)
{
    MpiBlockInfo fine_side;
    fine_side.block = BlockDomain(0, 6, 4, 1, 1, 1, 0, 0, 0, 0, 1, false, false, false);
    fine_side.owner_rank = 0;
    MpiBlockInfo::DirectionalHalo coarse_neighbor;
    coarse_neighbor.direction = 1;
    coarse_neighbor.neighbor_block = BlockId::from_index(1);
    coarse_neighbor.neighbor_rank = 1;
    coarse_neighbor.resolution_ratio = 1;
    coarse_neighbor.resolution_denom = 2;
    fine_side.communication_halos[1] = coarse_neighbor;

    MpiBlockInfo coarse_side;
    coarse_side.block = BlockDomain(1, 6, 4, 1, 1, 1, 0, 0, 4, 0, 0, false, false, false);
    coarse_side.owner_rank = 1;
    MpiBlockInfo::DirectionalHalo fine_neighbor;
    fine_neighbor.direction = 4;
    fine_neighbor.neighbor_block = BlockId::from_index(0);
    fine_neighbor.neighbor_rank = 0;
    fine_neighbor.resolution_ratio = 2;
    fine_neighbor.resolution_denom = 1;
    coarse_side.communication_halos[4] = fine_neighbor;

    EXPECT_NO_THROW(BlockHaloPlan::from_block_infos({fine_side, coarse_side}));

    MpiBlockInfo bad = fine_side;
    bad.communication_halos[1].resolution_ratio = 3;
    bad.communication_halos[1].resolution_denom = 1;
    EXPECT_THROW(BlockHaloPlan::from_block_infos({bad}), opencal::ConfigValidationFailed);
}
