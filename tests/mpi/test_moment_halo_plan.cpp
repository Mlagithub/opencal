#include "mpi_halo_test_helpers.hpp"

TEST(MomentMpiHalo, PayloadLayoutMatchesMomentState)
{
    using L2 = core::lattice::D2Q9;
    using L3 = core::lattice::D3Q27;
    EXPECT_EQ(
        Halo<L2>::payload_size,
        std::size_t(1 + L2::D + opencal::representation::moment::MomentLayout<L2::D>::n_pi + 1));
    EXPECT_EQ(
        Halo<L3>::payload_size,
        std::size_t(1 + L3::D + opencal::representation::moment::MomentLayout<L3::D>::n_pi + 1));
}

TEST(MomentMpiHalo, SkipsSelfWrappingPeriodicHalos)
{
    using Lattice = core::lattice::D2Q9;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {1, 1, 1};
    spec.halo_radius = 1;
    spec.per_x = true;
    spec.per_y = true;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 1, spec);
    ASSERT_EQ(forest.num_blocks(), 1u);

    std::vector<std::vector<Index>> ranks{{0}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D2Q9);
    ASSERT_EQ(infos.size(), 1u);
    ASSERT_FALSE(infos[0].local_halos.empty());

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(make_block<Lattice>(*forest.blocks()[0]));
    auto before = blocks[0]->current_view().rho(0);

    std::vector<Block<Lattice> *> ptrs{blocks[0].get()};
    Halo<Lattice> halo;
    halo.init(ptrs, infos, std::make_unique<LoopbackTransport>());
    EXPECT_EQ(halo.message_count(), 0u);
    EXPECT_EQ(halo.local_copy_count(), 0u);
    EXPECT_EQ(halo.skipped_self_halos(), infos[0].local_halos.size());

    halo.begin(blocks);
    halo.end(blocks);
    EXPECT_EQ(blocks[0]->current_view().rho(0), before);
}

TEST(MomentMpiHalo, DeduplicatesInactiveAxisDirections)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    ASSERT_EQ(forest.num_blocks(), 2u);

    std::vector<std::vector<Index>> ranks{{0, 1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);

    std::size_t raw_local_halos = 0;
    for (const auto &info : infos)
        raw_local_halos += info.local_halos.size();
    EXPECT_EQ(raw_local_halos, 18u);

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
    EXPECT_EQ(halo.local_copy_count(), 2u);
    EXPECT_EQ(halo.deduplicated_directions(), 16u);

    halo.begin(blocks);
    halo.end(blocks);

    // The shared x face body is copied in both directions; the other two axes
    // have no halo because they are not decomposed.
    auto b0 = blocks[0]->current_view();
    auto b1 = blocks[1]->current_view();
    const auto &block0_domain = blocks[0]->block_domain;
    const auto &block1_domain = blocks[1]->block_domain;
    const Index block0_source =
        flat_index_for(block0_domain, static_cast<int>(block0_domain.inner_x_end()) - 1,
                       static_cast<int>(block0_domain.inner_y_begin()),
                       static_cast<int>(block0_domain.inner_z_begin()));
    const Index block0_destination =
        flat_index_for(block0_domain, static_cast<int>(block0_domain.inner_x_end()),
                       static_cast<int>(block0_domain.inner_y_begin()),
                       static_cast<int>(block0_domain.inner_z_begin()));
    const Index block1_source =
        flat_index_for(block1_domain, static_cast<int>(block1_domain.inner_x_begin()),
                       static_cast<int>(block1_domain.inner_y_begin()),
                       static_cast<int>(block1_domain.inner_z_begin()));
    const Index block1_destination =
        flat_index_for(block1_domain, static_cast<int>(block1_domain.inner_x_begin()) - 1,
                       static_cast<int>(block1_domain.inner_y_begin()),
                       static_cast<int>(block1_domain.inner_z_begin()));
    EXPECT_EQ(b1.rho(block1_destination), node_rho<Lattice>(0, block0_source));
    EXPECT_EQ(b0.rho(block0_destination), node_rho<Lattice>(1, block1_source));
}

TEST(MomentMpiHalo, SymmetricTagsForCrossRankFaceMessages)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);

    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 2u);
    ASSERT_EQ(infos[0].communication_halos.size(), 9u);
    ASSERT_EQ(infos[1].communication_halos.size(), 9u);

    auto block0 = make_d3_block(infos[0].block);
    auto block1 = make_d3_block(infos[1].block);
    std::vector<Block<Lattice> *> ptrs0{block0.get()};
    std::vector<Block<Lattice> *> ptrs1{block1.get()};
    std::vector<communication::MpiBlockInfo> info0{infos[0]};
    std::vector<communication::MpiBlockInfo> info1{infos[1]};

    Halo<Lattice> halo0;
    Halo<Lattice> halo1;
    halo0.init(ptrs0, info0, std::make_unique<LoopbackTransport>());
    halo1.init(ptrs1, info1, std::make_unique<LoopbackTransport>());

    EXPECT_EQ(halo0.message_count(), 1u);
    EXPECT_EQ(halo1.message_count(), 1u);
    EXPECT_EQ(halo0.deduplicated_directions(), 8u);
    EXPECT_EQ(halo1.deduplicated_directions(), 8u);
    ASSERT_EQ(halo0.message_tags().size(), 1u);
    ASSERT_EQ(halo1.message_tags().size(), 1u);
    EXPECT_EQ(halo0.message_tags()[0], halo1.message_tags()[0]);
}

TEST(MomentMpiHalo, RejectsMalformedHaloTopology)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0, 1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);

    auto blocks0 = make_d3_block(infos[0].block);
    auto blocks1 = make_d3_block(infos[1].block);
    std::vector<Block<Lattice> *> ptrs{blocks0.get(), blocks1.get()};
    std::vector<Block<Lattice> *> ptrs_one{blocks0.get()};

    Halo<Lattice> halo;
    std::vector<communication::MpiBlockInfo> broken{infos[0], infos[1]};
    ASSERT_FALSE(broken[0].local_halos.empty());
    broken[0].local_halos.begin()->second.recv_nodes.pop_back();
    EXPECT_THROW(halo.init(ptrs, broken, std::make_unique<LoopbackTransport>()),
                 ::opencal::ConfigValidationFailed);

    EXPECT_THROW(halo.init(ptrs_one, infos, std::make_unique<LoopbackTransport>()),
                 ::opencal::ConfigValidationFailed);

    std::vector<communication::MpiBlockInfo> swapped{infos[1], infos[0]};
    EXPECT_THROW(halo.init(ptrs, swapped, std::make_unique<LoopbackTransport>()),
                 ::opencal::ConfigValidationFailed);

    EXPECT_THROW(halo.init(ptrs, infos, nullptr), ::opencal::ConfigValidationFailed);
}

TEST(MomentMpiHalo, InitRejectsNonPowerOfTwoAmrResolutionRatio)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0, 1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_FALSE(infos[0].local_halos.empty());
    infos[0].local_halos.begin()->second.resolution_ratio = 3;

    auto blocks0 = make_d3_block(infos[0].block);
    auto blocks1 = make_d3_block(infos[1].block);
    std::vector<Block<Lattice> *> ptrs{blocks0.get(), blocks1.get()};
    Halo<Lattice> halo;
    EXPECT_THROW(halo.init(ptrs, infos, std::make_unique<LoopbackTransport>()),
                 ::opencal::ConfigValidationFailed);
}

