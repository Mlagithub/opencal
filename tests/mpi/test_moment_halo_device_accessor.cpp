#include "mpi_halo_test_helpers.hpp"

TEST(MomentMpiHalo, DeviceAccessorRoutesPackAndUnpack)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 2};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 4, spec);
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

    const Index ghost = [&]()
    {
        const auto &block_domain = blocks[0]->block_domain;
        return flat_index_for(block_domain, 0, static_cast<int>(block_domain.inner_y_begin()),
                              static_cast<int>(block_domain.inner_z_begin()));
    }();
    const real_t before = blocks[0]->current_view().rho(ghost);

    RecordingDeviceHalo device(Halo<Lattice>::payload_size);
    halo.begin(blocks, &device);
    halo.end(blocks, &device);

    EXPECT_EQ(device.pack_blocks.size(), halo.local_copy_count());
    EXPECT_EQ(device.unpack_blocks.size(), halo.local_copy_count());
    EXPECT_EQ(device.pack_nodes.size(), device.unpack_nodes.size());
    for (std::size_t i = 0; i < device.pack_nodes.size(); ++i)
    {
        EXPECT_FALSE(device.pack_nodes[i].empty());
        EXPECT_EQ(device.pack_nodes[i].size(), device.unpack_nodes[i].size());
    }
    // 设备路径不碰宿主视图：ghost 的宿主 rho 保持交换前的值。
    EXPECT_EQ(blocks[0]->current_view().rho(ghost), before);
}

TEST(MomentMpiHalo, DeviceAccessorRoutesCrossRankMessage)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);

    auto block0 = make_d3_block(infos[0].block);
    std::vector<Block<Lattice> *> ptrs0{block0.get()};
    std::vector<communication::MpiBlockInfo> info0{infos[0]};
    Halo<Lattice> halo;
    halo.init(ptrs0, info0, std::make_unique<LoopbackTransport>());
    ASSERT_EQ(halo.message_count(), 1u);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(std::move(block0));
    RecordingDeviceHalo device(Halo<Lattice>::payload_size);
    halo.begin(blocks, &device);
    halo.end(blocks, &device);

    EXPECT_EQ(device.pack_blocks, std::vector<int>({0}));
    EXPECT_EQ(device.unpack_blocks, std::vector<int>({0}));
    EXPECT_EQ(device.pack_nodes.size(), 1u);
    EXPECT_EQ(device.unpack_nodes.size(), 1u);
}

TEST(MomentMpiHalo, DeviceAccessorSkipsSelfWrappingPeriodicHalo)
{
    using Lattice = core::lattice::D2Q9;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {1, 1, 1};
    spec.halo_radius = 1;
    spec.per_x = true;
    spec.per_y = true;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 1, spec);
    std::vector<std::vector<Index>> ranks{{0}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D2Q9);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(make_block<Lattice>(*forest.blocks()[0]));
    std::vector<Block<Lattice> *> ptrs{blocks[0].get()};
    Halo<Lattice> halo;
    halo.init(ptrs, infos, std::make_unique<LoopbackTransport>());
    ASSERT_GT(halo.skipped_self_halos(), 0u);

    RecordingDeviceHalo device(Halo<Lattice>::payload_size);
    halo.begin(blocks, &device);
    halo.end(blocks, &device);
    EXPECT_TRUE(device.pack_blocks.empty());
    EXPECT_TRUE(device.unpack_blocks.empty());
}

