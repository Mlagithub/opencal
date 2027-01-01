#include "mpi_halo_test_helpers.hpp"

TEST(MomentMpiHalo, ExchangesEveryFaceEdgeAndCornerGhost)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 2};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 4, spec);
    ASSERT_EQ(forest.num_blocks(), 8u);

    std::vector<std::vector<Index>> ranks{{0, 1, 2, 3, 4, 5, 6, 7}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    std::vector<Block<Lattice> *> ptrs;
    for (const auto &info : infos)
    {
        blocks.push_back(make_d3_block(info.block));
        ptrs.push_back(blocks.back().get());
    }

    Halo<Lattice> halo;
    halo.init(ptrs, infos, std::make_unique<LoopbackTransport>());
    EXPECT_EQ(halo.message_count(), 0u);
    EXPECT_EQ(halo.local_copy_count(), 56u);

    halo.begin(blocks);
    halo.end(blocks);
    expect_ghosts_from_neighbours<Lattice>(infos, blocks, 4, 4, 4);
}

TEST(MomentMpiHalo, LocalCopyHandlesUnequalBlockSizes)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    // The odd x extent splits into blocks of different local sizes; the copy
    // must validate each node list against the block that owns those indices.
    auto forest = domain::DomainDecomposer::generate_uniform(5, 2, 2, spec);
    ASSERT_EQ(forest.num_blocks(), 2u);
    ASSERT_NE(forest.blocks()[0]->total_nodes(), forest.blocks()[1]->total_nodes());

    std::vector<std::vector<Index>> ranks{{0, 1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    std::vector<Block<Lattice> *> ptrs;
    for (const auto &info : infos)
    {
        blocks.push_back(make_d3_block(info.block));
        ptrs.push_back(blocks.back().get());
    }

    Halo<Lattice> halo;
    ASSERT_NO_THROW(halo.init(ptrs, infos, std::make_unique<LoopbackTransport>()));
    EXPECT_EQ(halo.message_count(), 0u);
    EXPECT_EQ(halo.local_copy_count(), 2u);

    halo.begin(blocks);
    halo.end(blocks);
    expect_ghosts_from_neighbours<Lattice>(infos, blocks, 5, 2, 2,
                                           /*expect_every_shell=*/false);
}

TEST(MomentMpiHalo, LocalCopyHandlesUnequalSizesOnEveryAxis)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 2};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(5, 2, 2, spec);
    ASSERT_EQ(forest.num_blocks(), 8u);

    std::vector<std::vector<Index>> ranks{{0, 1, 2, 3, 4, 5, 6, 7}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    std::vector<Block<Lattice> *> ptrs;
    for (const auto &info : infos)
    {
        blocks.push_back(make_d3_block(info.block));
        ptrs.push_back(blocks.back().get());
    }

    Halo<Lattice> halo;
    ASSERT_NO_THROW(halo.init(ptrs, infos, std::make_unique<LoopbackTransport>()));
    EXPECT_EQ(halo.message_count(), 0u);
    EXPECT_EQ(halo.local_copy_count(), 56u);

    halo.begin(blocks);
    halo.end(blocks);
    expect_ghosts_from_neighbours<Lattice>(infos, blocks, 5, 2, 2);
}

