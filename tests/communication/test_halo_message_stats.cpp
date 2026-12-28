// ============================================================================
//  test_halo_message_stats.cpp — per-step message count and byte accounting
// ============================================================================

#include <OpenCAL/communication/halo_tag_codec.hpp>
#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/pipeline/moment/moment_halo_exchange.hpp>
#include <OpenCAL/pipeline/moment_block.hpp>
#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>
#include <OpenCAL/pipeline/pdf/mpi_halo_exchange.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#undef ASSERT_EQ
#undef ASSERT_NE
#undef ASSERT_LT
#undef ASSERT_LE
#undef ASSERT_GT
#undef ASSERT_GE
#undef ASSERT_NEAR

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace
{
    using opencal::LatticeTag;
    using opencal::communication::HaloTagCodec;
    using opencal::communication::IHaloTransport;
    using opencal::communication::MpiBlockInfo;
    using opencal::core::Index;
    using opencal::core::real_t;
    using opencal::domain::BlockDomain;
    using opencal::domain::BlockId;
    using opencal::pipeline::LocalDomain;
    using opencal::pipeline::MomentBlock;
    using opencal::pipeline::moment::MomentMpiHalo;
    using opencal::pipeline::pdf::FullPdfPack;
    using opencal::pipeline::pdf::MpiHaloExchange;

    class NoopTransport final : public IHaloTransport
    {
      public:
        void isend(int /*target_rank*/, const void * /*buffer*/, std::size_t /*bytes*/,
                   int /*tag*/) override
        {
        }

        void irecv(int /*source_rank*/, void * /*buffer*/, std::size_t /*bytes*/,
                   int /*tag*/) override
        {
        }

        void wait_all() override
        {
        }
    };

    struct PatchIdentity
    {
        BlockId neighbor_block{};
        int neighbor_rank = -1;
        std::vector<Index> send_nodes;
        std::vector<Index> recv_nodes;
    };

    struct DirectionStats
    {
        std::size_t raw_count = 0;
        std::size_t raw_nodes = 0;
        std::size_t merged_count = 0;
        std::size_t merged_nodes = 0;
    };

    DirectionStats collect_direction_stats(const MpiBlockInfo &info)
    {
        DirectionStats stats;
        const BlockId local_id = BlockId::from_index(info.block.block_id());
        std::vector<PatchIdentity> seen;
        for (const auto &entry : info.communication_halos)
        {
            const auto &halo = entry.second;
            if (halo.neighbor_rank < 0 || halo.neighbor_block == local_id ||
                halo.send_nodes.empty())
                continue;
            ++stats.raw_count;
            stats.raw_nodes += halo.send_nodes.size();
            const bool duplicate =
                std::any_of(seen.begin(), seen.end(),
                            [&](const PatchIdentity &identity)
                            {
                                return identity.neighbor_block == halo.neighbor_block &&
                                       identity.neighbor_rank == halo.neighbor_rank &&
                                       identity.send_nodes == halo.send_nodes &&
                                       identity.recv_nodes == halo.recv_nodes;
                            });
            if (duplicate)
                continue;
            seen.push_back(PatchIdentity{halo.neighbor_block, halo.neighbor_rank, halo.send_nodes,
                                         halo.recv_nodes});
            ++stats.merged_count;
            stats.merged_nodes += halo.send_nodes.size();
        }
        return stats;
    }

    std::vector<MpiBlockInfo> build_cross_rank_block()
    {
        opencal::domain::BlockDecompositionSpec spec;
        spec.blocks = {2, 2, 1};
        spec.halo_radius = 1;
        const auto forest = opencal::domain::DomainDecomposer::generate_uniform(4, 4, 2, spec);
        const std::vector<std::vector<Index>> ranks{{0}, {1, 2, 3}};
        const auto all_infos =
            opencal::communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
        EXPECT_EQ(all_infos.size(), 4u);
        return {all_infos[0]};
    }

    void prepare_pdf_assembly(opencal::SimulationAssembly &sim, const MpiBlockInfo &info)
    {
        sim.blocks.emplace_back();
        auto &block = sim.block();
        block.nx = info.block.nx();
        block.ny = info.block.ny();
        block.nz = info.block.nz();
        block.info = info;
        block.distributed = true;
        block.add_fluid_distribution("f", LatticeTag::D3Q27, /*has_force=*/false,
                                     /*has_macro=*/true);
    }

    std::unique_ptr<MomentBlock<opencal::core::lattice::D3Q27, real_t, real_t>> make_moment_block(
        const BlockDomain &block_domain)
    {
        using Lattice = opencal::core::lattice::D3Q27;
        using Kernel =
            opencal::dynamics::relaxation::MomentRelaxationKernel<Lattice, real_t, real_t>;
        using Block = MomentBlock<Lattice, real_t, real_t>;
        typename Kernel::Grid grid;
        grid.nx = static_cast<int>(block_domain.nx());
        grid.ny = static_cast<int>(block_domain.ny());
        grid.nz = static_cast<int>(block_domain.nz());
        grid.periodic = {false, false, false};
        std::vector<std::uint8_t> solid(static_cast<std::size_t>(block_domain.total_nodes()), 0);
        std::vector<opencal::core::SurfaceData> links;
        return std::make_unique<Block>(block_domain, grid, std::move(solid), std::move(links),
                                       real_t(1.7));
    }
} // namespace

TEST(HaloMessageStats, PdfMergesInactiveAxisDirections)
{
    const std::vector<MpiBlockInfo> local_infos = build_cross_rank_block();
    const MpiBlockInfo &info = local_infos.front();
    const DirectionStats stats = collect_direction_stats(info);
    EXPECT_EQ(stats.raw_count, 9u);
    EXPECT_EQ(stats.raw_nodes, 30u);
    EXPECT_EQ(stats.merged_count, 3u);
    EXPECT_EQ(stats.merged_nodes, 10u);

    LocalDomain local_domain;
    local_domain.blocks = local_infos;
    opencal::SimulationAssembly sim;
    prepare_pdf_assembly(sim, info);

    MpiHaloExchange exchange;
    exchange.init(std::move(local_domain), sim, std::make_unique<NoopTransport>(),
                  std::make_unique<FullPdfPack>());

    const std::size_t header_words = HaloTagCodec::wire_header_words();
    const std::size_t payload_per_node = 27u;
    const std::size_t merged_bytes =
        (stats.merged_count * header_words + stats.merged_nodes * payload_per_node) *
        sizeof(real_t);
    const std::size_t raw_bytes =
        (stats.raw_count * header_words + stats.raw_nodes * payload_per_node) * sizeof(real_t);

    EXPECT_EQ(exchange.message_count(), 3u);
    EXPECT_EQ(exchange.deduplicated_directions(), 6u);
    EXPECT_EQ(exchange.message_bytes(), merged_bytes);
    EXPECT_LE(exchange.message_count(), stats.raw_count);
    EXPECT_LE(exchange.message_bytes(), raw_bytes);
}

TEST(HaloMessageStats, MomentMergedCountAndBytesMatchDeduplicatedBaseline)
{
    using Lattice = opencal::core::lattice::D3Q27;
    using Halo = MomentMpiHalo<Lattice, real_t, real_t, opencal::dynamics::relaxation::NoSgs>;
    const std::vector<MpiBlockInfo> local_infos = build_cross_rank_block();
    const MpiBlockInfo &info = local_infos.front();
    const DirectionStats stats = collect_direction_stats(info);
    EXPECT_EQ(stats.raw_count, 9u);
    EXPECT_EQ(stats.raw_nodes, 30u);
    EXPECT_EQ(stats.merged_count, 3u);
    EXPECT_EQ(stats.merged_nodes, 10u);

    auto block = make_moment_block(info.block);
    std::vector<MomentBlock<Lattice, real_t, real_t> *> block_ptrs{block.get()};
    Halo halo;
    halo.init(block_ptrs, local_infos, std::make_unique<NoopTransport>());

    const std::size_t header_words = HaloTagCodec::wire_header_words();
    const std::size_t merged_bytes =
        (stats.merged_count * header_words + stats.merged_nodes * Halo::payload_size) *
        sizeof(real_t);
    const std::size_t raw_bytes =
        (stats.raw_count * header_words + stats.raw_nodes * Halo::payload_size) * sizeof(real_t);

    EXPECT_EQ(halo.message_count(), 3u);
    EXPECT_EQ(halo.deduplicated_directions(), 6u);
    EXPECT_EQ(halo.message_bytes(), merged_bytes);
    EXPECT_LE(halo.message_count(), stats.raw_count);
    EXPECT_LE(halo.message_bytes(), raw_bytes);
}
