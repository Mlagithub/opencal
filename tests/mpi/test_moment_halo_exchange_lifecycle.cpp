#include "mpi_halo_test_helpers.hpp"

TEST(MomentMpiHalo, CrossRankExchangeAcceptsPeerSignedHeader)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);

    auto block = make_d3_block(infos[0].block);
    std::vector<Block<Lattice> *> ptrs{block.get()};
    std::vector<communication::MpiBlockInfo> info{infos[0]};
    Halo<Lattice> halo;
    halo.init(ptrs, info, std::make_unique<LoopbackTransport>());
    ASSERT_EQ(halo.message_count(), 1u);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(std::move(block));
    EXPECT_NO_THROW(halo.begin(blocks));
    EXPECT_NO_THROW(halo.end(blocks));
}

TEST(MomentMpiHalo, BeginPostsTransfersAndEndWaitsForThem)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);

    auto block = make_d3_block(infos[0].block);
    std::vector<Block<Lattice> *> ptrs{block.get()};
    std::vector<communication::MpiBlockInfo> info{infos[0]};
    auto transport = std::make_unique<LoopbackTransport>();
    auto *raw_transport = transport.get();
    std::vector<std::string> events;
    raw_transport->events = &events;

    Halo<Lattice> halo;
    halo.init(ptrs, info, std::move(transport));
    ASSERT_EQ(halo.message_count(), 1u);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(std::move(block));
    halo.begin(blocks);
    EXPECT_FALSE(events.empty());
    EXPECT_NE(std::find(events.begin(), events.end(), "isend"), events.end());
    EXPECT_NE(std::find(events.begin(), events.end(), "irecv"), events.end());
    EXPECT_EQ(std::find(events.begin(), events.end(), "wait_all"), events.end());
    halo.end(blocks);
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(events.back(), "wait_all");
}

TEST(MomentMpiHalo, RejectsSelfSignedHeaderOnReceive)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);

    auto block = make_d3_block(infos[0].block);
    std::vector<Block<Lattice> *> ptrs{block.get()};
    std::vector<communication::MpiBlockInfo> info{infos[0]};
    auto transport = std::make_unique<LoopbackTransport>();
    transport->swap_header_direction = false;
    Halo<Lattice> halo;
    halo.init(ptrs, info, std::move(transport));
    ASSERT_EQ(halo.message_count(), 1u);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(std::move(block));
    ASSERT_NO_THROW(halo.begin(blocks));
    EXPECT_THROW(halo.end(blocks), ::opencal::ConfigValidationFailed);
}

TEST(MpiHaloExchange, ExchangesWithPeerSignedHeader)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 2u);

    opencal::pipeline::LocalDomain local_domain;
    local_domain.blocks.push_back(infos[0]);

    opencal::SimulationAssembly sim;
    sim.blocks.emplace_back();
    sim.block().nx = infos[0].block.nx();
    sim.block().ny = infos[0].block.ny();
    sim.block().nz = infos[0].block.nz();
    sim.block().info = infos[0];
    sim.block().distributed = true;
    sim.block().add_fluid_distribution("f", LatticeTag::D3Q27,
                                       /*has_force=*/false, /*has_macro=*/true);

    pipeline::pdf::MpiHaloExchange exchange;
    ASSERT_NO_THROW(exchange.init(std::move(local_domain), sim,
                                  std::make_unique<LoopbackTransport>(),
                                  std::make_unique<pipeline::pdf::FullPdfPack>()));
    ASSERT_NO_THROW(exchange.begin(0));
    EXPECT_NO_THROW(exchange.end());
}

TEST(MpiHaloExchange, BeginPostsWithoutWaitingUntilEnd)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 2u);

    opencal::pipeline::LocalDomain local_domain;
    local_domain.blocks.push_back(infos[0]);

    opencal::SimulationAssembly sim;
    sim.blocks.emplace_back();
    sim.block().nx = infos[0].block.nx();
    sim.block().ny = infos[0].block.ny();
    sim.block().nz = infos[0].block.nz();
    sim.block().info = infos[0];
    sim.block().distributed = true;
    sim.block().add_fluid_distribution("f", LatticeTag::D3Q27,
                                       /*has_force=*/false, /*has_macro=*/true);

    auto transport = std::make_unique<LoopbackTransport>();
    auto *raw_transport = transport.get();
    std::vector<std::string> events;
    raw_transport->events = &events;

    pipeline::pdf::MpiHaloExchange exchange;
    ASSERT_NO_THROW(exchange.init(std::move(local_domain), sim, std::move(transport),
                                  std::make_unique<pipeline::pdf::FullPdfPack>()));
    ASSERT_NO_THROW(exchange.begin(0));
    EXPECT_NE(std::find(events.begin(), events.end(), "isend"), events.end());
    EXPECT_NE(std::find(events.begin(), events.end(), "irecv"), events.end());
    EXPECT_EQ(std::find(events.begin(), events.end(), "wait_all"), events.end());
    ASSERT_NO_THROW(exchange.end());
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(events.back(), "wait_all");
}

TEST(MpiHaloExchange, DevicePathBatchesSynchronizationPerPhase)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1, 2, 3}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 4u);
    ASSERT_GT(infos[0].communication_halos.size(), 1u);

    opencal::pipeline::LocalDomain local_domain;
    local_domain.blocks.push_back(infos[0]);

    opencal::SimulationAssembly sim;
    sim.blocks.emplace_back();
    sim.block().nx = infos[0].block.nx();
    sim.block().ny = infos[0].block.ny();
    sim.block().nz = infos[0].block.nz();
    sim.block().info = infos[0];
    sim.block().distributed = true;
    sim.block().add_fluid_distribution("f", LatticeTag::D3Q27, /*has_force=*/false,
                                       /*has_macro=*/true);

    int sync_calls = 0;
    auto transport = std::make_unique<LoopbackTransport>();
    transport->device_buffers = true;
    pipeline::pdf::MpiHaloExchange exchange;
    ASSERT_NO_THROW(exchange.init(std::move(local_domain), sim, std::move(transport),
                                  std::make_unique<CountingDevicePackStrategy>(&sync_calls)));
    EXPECT_TRUE(exchange.uses_device_transfer());

    exchange.begin(0);
    EXPECT_EQ(sync_calls, 1);
    exchange.end();
#ifdef NDEBUG
    EXPECT_EQ(sync_calls, 1);
#else
    EXPECT_EQ(sync_calls, 2);
#endif
}

TEST(MpiHaloExchange, InitRejectsNonPowerOfTwoAmrResolutionRatio)
{
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 2u);
    ASSERT_FALSE(infos[0].communication_halos.empty());
    infos[0].communication_halos.begin()->second.resolution_ratio = 3;

    opencal::pipeline::LocalDomain local_domain;
    local_domain.blocks.push_back(infos[0]);

    opencal::SimulationAssembly sim;
    sim.blocks.emplace_back();
    sim.block().nx = infos[0].block.nx();
    sim.block().ny = infos[0].block.ny();
    sim.block().nz = infos[0].block.nz();
    sim.block().info = infos[0];
    sim.block().distributed = true;
    sim.block().add_fluid_distribution("f", LatticeTag::D3Q27,
                                       /*has_force=*/false, /*has_macro=*/true);

    pipeline::pdf::MpiHaloExchange exchange;
    EXPECT_THROW(exchange.init(std::move(local_domain), sim, std::make_unique<LoopbackTransport>(),
                               std::make_unique<pipeline::pdf::FullPdfPack>()),
                 ::opencal::ConfigValidationFailed);
}

TEST(MpiHaloExchange, RejectsSelfSignedHeaderOnReceive)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 2u);

    opencal::pipeline::LocalDomain local_domain;
    local_domain.blocks.push_back(infos[0]);

    opencal::SimulationAssembly sim;
    sim.blocks.emplace_back();
    sim.block().nx = infos[0].block.nx();
    sim.block().ny = infos[0].block.ny();
    sim.block().nz = infos[0].block.nz();
    sim.block().info = infos[0];
    sim.block().distributed = true;
    sim.block().add_fluid_distribution("f", LatticeTag::D3Q27,
                                       /*has_force=*/false, /*has_macro=*/true);

    auto transport = std::make_unique<LoopbackTransport>();
    transport->swap_header_direction = false;
    pipeline::pdf::MpiHaloExchange exchange;
    ASSERT_NO_THROW(exchange.init(std::move(local_domain), sim, std::move(transport),
                                  std::make_unique<pipeline::pdf::FullPdfPack>()));
    ASSERT_NO_THROW(exchange.begin(0));
    EXPECT_THROW(exchange.end(), ::opencal::ConfigValidationFailed);
}

TEST(MomentMpiHalo, InitRejectsNullTransportAndClearsState)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);

    auto block = make_d3_block(infos[0].block);
    std::vector<Block<Lattice> *> ptrs{block.get()};
    std::vector<communication::MpiBlockInfo> info{infos[0]};
    Halo<Lattice> halo;
    halo.init(ptrs, info, std::make_unique<LoopbackTransport>());
    ASSERT_EQ(halo.message_count(), 1u);

    EXPECT_THROW(halo.init(ptrs, info, nullptr), ::opencal::ConfigValidationFailed);
    EXPECT_EQ(halo.message_count(), 0u);
    EXPECT_EQ(halo.skipped_self_halos(), 0u);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(std::move(block));
    EXPECT_THROW(halo.begin(blocks), std::logic_error);
}

TEST(MpiHaloExchange, InitRejectsNullArgumentsAndStaysUninitialized)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 2u);

    const auto make_local_domain = [&]()
    {
        opencal::pipeline::LocalDomain local_domain;
        local_domain.blocks.push_back(infos[0]);
        return local_domain;
    };

    opencal::SimulationAssembly sim;
    sim.blocks.emplace_back();
    sim.block().nx = infos[0].block.nx();
    sim.block().ny = infos[0].block.ny();
    sim.block().nz = infos[0].block.nz();
    sim.block().info = infos[0];
    sim.block().distributed = true;
    sim.block().add_fluid_distribution("f", LatticeTag::D3Q27,
                                       /*has_force=*/false, /*has_macro=*/true);

    pipeline::pdf::MpiHaloExchange exchange;
    EXPECT_THROW(exchange.init(make_local_domain(), sim, nullptr,
                               std::make_unique<pipeline::pdf::FullPdfPack>()),
                 ::opencal::ConfigValidationFailed);
    EXPECT_THROW(
        exchange.init(make_local_domain(), sim, std::make_unique<LoopbackTransport>(), nullptr),
        ::opencal::ConfigValidationFailed);
    EXPECT_NO_THROW(exchange.begin(0));
    EXPECT_NO_THROW(exchange.end());
}

TEST(MomentMpiHalo, RejectsCorruptedWireHeaderBeforeUnpack)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);

    auto block = make_d3_block(infos[0].block);
    std::vector<Block<Lattice> *> ptrs{block.get()};
    std::vector<communication::MpiBlockInfo> info{infos[0]};

    auto magic_transport = std::make_unique<LoopbackTransport>();
    magic_transport->mutate_received = [](void *buffer, std::size_t bytes)
    {
        ASSERT_GE(bytes, sizeof(std::uint32_t));
        auto *words = static_cast<real_t *>(buffer);
        words[0] = real_t(0);
    };
    Halo<Lattice> magic_halo;
    magic_halo.init(ptrs, info, std::move(magic_transport));
    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(std::move(block));
    ASSERT_NO_THROW(magic_halo.begin(blocks));
    EXPECT_THROW(magic_halo.end(blocks), ::opencal::ConfigValidationFailed);

    auto identity_transport = std::make_unique<LoopbackTransport>();
    identity_transport->mutate_received = [](void *buffer, std::size_t bytes)
    {
        ASSERT_GE(bytes, sizeof(std::uint32_t));
        // Wire header 字段顺序: magic, version, source_block, destination_block。
        auto *raw = static_cast<std::uint8_t *>(buffer);
        std::uint32_t dead = kInvalidSourceBlock;
        std::memcpy(raw + 2 * sizeof(std::uint32_t), &dead, sizeof(dead));
    };
    Halo<Lattice> identity_halo;
    identity_halo.init(ptrs, info, std::move(identity_transport));
    ASSERT_NO_THROW(identity_halo.begin(blocks));
    EXPECT_THROW(identity_halo.end(blocks), ::opencal::ConfigValidationFailed);
}

TEST(MomentMpiHalo, ReduceForceRunsThroughPackedSum)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {1, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(2, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}};
    auto infos = communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    auto block = make_d3_block(infos[0].block);
    std::vector<Block<Lattice> *> ptrs{block.get()};

    Halo<Lattice> halo;
    halo.init(ptrs, infos, std::make_unique<LoopbackTransport>());

    domain::ForceAccumulator<3> force;
    force.resize_zones(2);
    force.add_zone(0, {real_t(1), real_t(2), real_t(3)}, {kHalf, real_t(0), real_t(0)},
                   {kHalf, real_t(2), real_t(3)}, {real_t(1), real_t(0), real_t(0)});
    halo.reduce_force(force);

    EXPECT_EQ(force.zone_total(0)[0], real_t(1));
    EXPECT_EQ(force.total()[2], real_t(3));
    EXPECT_EQ(force.zone_total(1)[0], real_t(0));
}

