#include "mpi_halo_test_helpers.hpp"

TEST(MomentMpiHalo, DeviceTransferMatchesHostStagingBitwise)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1, 2, 3}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 4u);

    auto make_blocks = [&](std::vector<std::unique_ptr<Block<Lattice>>> &blocks)
    { blocks.push_back(make_d3_block(infos[0].block)); };
    std::vector<std::unique_ptr<Block<Lattice>>> host_blocks;
    std::vector<std::unique_ptr<Block<Lattice>>> device_blocks;
    std::vector<std::unique_ptr<Block<Lattice>>> fallback_blocks;
    make_blocks(host_blocks);
    make_blocks(device_blocks);
    make_blocks(fallback_blocks);

    std::vector<Block<Lattice> *> host_ptrs{host_blocks[0].get()};
    std::vector<communication::MpiBlockInfo> host_info{infos[0]};
    Halo<Lattice> host_halo;
    auto host_transport = std::make_unique<LoopbackTransport>();
    host_transport->device_buffers = false;
    host_halo.init(host_ptrs, host_info, std::move(host_transport));
    host_halo.begin(host_blocks);
    EXPECT_FALSE(host_halo.uses_device_transfer());
    host_halo.end(host_blocks);

    std::vector<Block<Lattice> *> device_ptrs{device_blocks[0].get()};
    HostBackedDeviceHalo device_halo(device_ptrs);
    Halo<Lattice> device_exchange;
    auto device_transport = std::make_unique<LoopbackTransport>();
    device_transport->device_buffers = true;
    device_exchange.init(device_ptrs, host_info, std::move(device_transport));
    device_exchange.prepare_device(&device_halo);
    device_exchange.begin(device_blocks, &device_halo);
    EXPECT_TRUE(device_exchange.uses_device_transfer());
    device_exchange.end(device_blocks, &device_halo);
    EXPECT_GT(device_exchange.message_count(), 1u);
    // One sync in begin() before MPI_Isend; debug builds add one sync in end()
    // for wire-header verification while release builds skip that round-trip.
#ifdef NDEBUG
    EXPECT_GE(device_halo.sync_calls, 1);
#else
    EXPECT_EQ(device_halo.sync_calls, 2);
#endif

    std::vector<Block<Lattice> *> fallback_ptrs{fallback_blocks[0].get()};
    HostBackedDeviceHalo fallback_device(fallback_ptrs);
    Halo<Lattice> fallback_exchange;
    auto fallback_transport = std::make_unique<LoopbackTransport>();
    fallback_transport->device_buffers = false;
    fallback_exchange.init(fallback_ptrs, host_info, std::move(fallback_transport));
    fallback_exchange.prepare_device(&fallback_device);
    fallback_exchange.begin(fallback_blocks, &fallback_device);
    EXPECT_FALSE(fallback_exchange.uses_device_transfer());
    fallback_exchange.end(fallback_blocks, &fallback_device);
    EXPECT_EQ(fallback_device.sync_calls, 0);

    auto expect_same = [&](Block<Lattice> &lhs, Block<Lattice> &rhs)
    {
        const Index nodes = lhs.block_domain.total_nodes();
        auto left = lhs.current_view();
        auto right = rhs.current_view();
        for (Index n = 0; n < nodes; ++n)
        {
            EXPECT_EQ(left.rho(n), right.rho(n));
            for (int d = 0; d < Lattice::D; ++d)
                EXPECT_EQ(left.u(n, d), right.u(n, d));
            for (int c = 0; c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                 ++c)
            {
                EXPECT_EQ(lhs.kernel->post_pi(n, c), rhs.kernel->post_pi(n, c));
            }
            EXPECT_EQ(lhs.kernel->effective_omega(n), rhs.kernel->effective_omega(n));
        }
    };
    expect_same(*host_blocks[0], *device_blocks[0]);
    expect_same(*host_blocks[0], *fallback_blocks[0]);
}

TEST(MomentMpiHalo, DevicePrepareFailureFallsBackToHostStaging)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 2u);

    auto reference_block = make_d3_block(infos[0].block);
    auto fallback_block = make_d3_block(infos[0].block);
    std::vector<communication::MpiBlockInfo> info{infos[0]};

    std::vector<Block<Lattice> *> reference_ptrs{reference_block.get()};
    Halo<Lattice> reference_halo;
    reference_halo.init(reference_ptrs, info, std::make_unique<LoopbackTransport>());
    std::vector<std::unique_ptr<Block<Lattice>>> reference_blocks;
    reference_blocks.push_back(std::move(reference_block));
    reference_halo.begin(reference_blocks);
    reference_halo.end(reference_blocks);

    std::vector<Block<Lattice> *> fallback_ptrs{fallback_block.get()};
    HostBackedDeviceHalo fallback_device(fallback_ptrs);
    fallback_device.fail_alloc = true;
    auto fallback_transport = std::make_unique<LoopbackTransport>();
    fallback_transport->device_buffers = true;
    Halo<Lattice> fallback_halo;
    fallback_halo.init(fallback_ptrs, info, std::move(fallback_transport));
    fallback_halo.prepare_device(&fallback_device);
    std::vector<std::unique_ptr<Block<Lattice>>> fallback_blocks;
    fallback_blocks.push_back(std::move(fallback_block));
    fallback_halo.begin(fallback_blocks, &fallback_device);
    EXPECT_FALSE(fallback_halo.uses_device_transfer());
    fallback_halo.end(fallback_blocks, &fallback_device);

    const Index nodes = fallback_blocks[0]->block_domain.total_nodes();
    auto left = reference_blocks[0]->current_view();
    auto right = fallback_blocks[0]->current_view();
    for (Index n = 0; n < nodes; ++n)
    {
        EXPECT_EQ(left.rho(n), right.rho(n));
        for (int d = 0; d < Lattice::D; ++d)
            EXPECT_EQ(left.u(n, d), right.u(n, d));
        for (int c = 0; c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi; ++c)
            EXPECT_EQ(reference_blocks[0]->kernel->post_pi(n, c),
                      fallback_blocks[0]->kernel->post_pi(n, c));
        EXPECT_EQ(reference_blocks[0]->kernel->effective_omega(n),
                  fallback_blocks[0]->kernel->effective_omega(n));
    }
}

TEST(MomentMpiHalo, DeviceTransferWithoutMessagesReportsFalse)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {1, 1, 1};
    spec.halo_radius = 1;
    spec.per_x = true;
    spec.per_y = true;
    spec.per_z = true;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 4, spec);
    std::vector<std::vector<Index>> ranks{{0}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 1u);

    auto block = make_d3_block(infos[0].block);
    std::vector<Block<Lattice> *> ptrs{block.get()};
    HostBackedDeviceHalo device_halo(ptrs);
    auto transport = std::make_unique<LoopbackTransport>();
    transport->device_buffers = true;
    Halo<Lattice> halo;
    halo.init(ptrs, infos, std::move(transport));
    ASSERT_EQ(halo.message_count(), 0u);
    halo.prepare_device(&device_halo);
    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(std::move(block));
    halo.begin(blocks, &device_halo);
    EXPECT_FALSE(halo.uses_device_transfer());
    halo.end(blocks, &device_halo);
    EXPECT_FALSE(halo.uses_device_transfer());
}

TEST(MomentMpiHalo, DeviceTransferLocalCopiesUsePerCopyBuffers)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 2, spec);
    std::vector<std::vector<Index>> ranks{{0, 1, 2, 3}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 4u);

    auto build_blocks = [&](std::vector<std::unique_ptr<Block<Lattice>>> &blocks,
                            std::vector<Block<Lattice> *> &ptrs)
    {
        for (const auto &info : infos)
        {
            blocks.push_back(make_d3_block(info.block));
            ptrs.push_back(blocks.back().get());
        }
    };
    std::vector<std::unique_ptr<Block<Lattice>>> host_blocks;
    std::vector<std::unique_ptr<Block<Lattice>>> device_blocks;
    std::vector<Block<Lattice> *> host_ptrs;
    std::vector<Block<Lattice> *> device_ptrs;
    build_blocks(host_blocks, host_ptrs);
    build_blocks(device_blocks, device_ptrs);

    Halo<Lattice> host_halo;
    host_halo.init(host_ptrs, infos, std::make_unique<LoopbackTransport>());
    ASSERT_GT(host_halo.local_copy_count(), 0u);
    host_halo.begin(host_blocks);
    host_halo.end(host_blocks);

    HostBackedDeviceHalo device_halo(device_ptrs);
    auto transport = std::make_unique<LoopbackTransport>();
    transport->device_buffers = true;
    Halo<Lattice> device_exchange;
    device_exchange.init(device_ptrs, infos, std::move(transport));
    device_exchange.prepare_device(&device_halo);
    device_exchange.begin(device_blocks, &device_halo);
    EXPECT_FALSE(device_exchange.uses_device_transfer());
    device_exchange.end(device_blocks, &device_halo);
    EXPECT_GE(device_halo.sync_calls, 1);

    for (std::size_t block_index = 0; block_index < infos.size(); ++block_index)
    {
        const Index nodes = infos[block_index].block.total_nodes();
        auto left = host_blocks[block_index]->current_view();
        auto right = device_blocks[block_index]->current_view();
        for (Index n = 0; n < nodes; ++n)
        {
            EXPECT_EQ(left.rho(n), right.rho(n));
            for (int d = 0; d < Lattice::D; ++d)
                EXPECT_EQ(left.u(n, d), right.u(n, d));
            for (int c = 0; c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                 ++c)
                EXPECT_EQ(host_blocks[block_index]->kernel->post_pi(n, c),
                          device_blocks[block_index]->kernel->post_pi(n, c));
            EXPECT_EQ(host_blocks[block_index]->kernel->effective_omega(n),
                      device_blocks[block_index]->kernel->effective_omega(n));
        }
    }
}

