#include "mpi_halo_test_helpers.hpp"

TEST(MpiSymmetry, HaloInitRejectsAsymmetricLayoutOnEveryRank)
{
    const auto &mpi = ensure_mpi_environment();
    if (mpi.size() != 2)
        GTEST_SKIP() << "run this case through mpiexec -n 2";

    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    const std::vector<std::vector<Index>> ranks{{0}, {1}};
    const auto all_infos =
        communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    const int rank = mpi.rank();
    std::vector<communication::MpiBlockInfo> local_infos =
        local_infos_for_rank(all_infos, ranks, rank);
    ASSERT_EQ(local_infos.size(), 1u);
    auto block = make_d3_block(local_infos[0].block);
    std::vector<Block<Lattice> *> ptrs{block.get()};
    std::vector<Block<Lattice> *> empty_ptrs;

    Halo<Lattice> halo;
    EXPECT_THROW(halo.init(rank == 0 ? empty_ptrs : ptrs, local_infos,
                           std::make_unique<LoopbackTransport>()),
                 ::opencal::ConfigValidationFailed);
}

TEST(MpiSymmetry, HaloInitRejectsAsymmetricBoundaryAndTagFailuresOnEveryRank)
{
    const auto &mpi = ensure_mpi_environment();
    if (mpi.size() != 2)
        GTEST_SKIP() << "run this case through mpiexec -n 2";

    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 2, spec);
    const std::vector<std::vector<Index>> ranks{{0, 1}, {2, 3}};
    const auto all_infos =
        communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
    const int rank = mpi.rank();
    std::vector<communication::MpiBlockInfo> broken_infos =
        local_infos_for_rank(all_infos, ranks, rank);
    ASSERT_EQ(broken_infos.size(), 2u);
    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    std::vector<Block<Lattice> *> ptrs;
    for (const auto &info : broken_infos)
    {
        blocks.push_back(make_d3_block(info.block));
        ptrs.push_back(blocks.back().get());
    }

    // 仅 rank 0 破坏一个跨 rank halo 的发送/接收节点数；另一 rank 的本地规划
    // 必须经全局归约得知失败并一起抛出，而不是进入 key 摘要集合通信挂死。
    if (rank == 0)
    {
        for (auto &entry : broken_infos[0].communication_halos)
        {
            if (entry.second.neighbor_rank >= 0)
            {
                ASSERT_FALSE(entry.second.recv_nodes.empty());
                entry.second.recv_nodes.pop_back();
                break;
            }
        }
    }
    Halo<Lattice> halo;
    EXPECT_THROW(halo.init(ptrs, broken_infos, std::make_unique<LoopbackTransport>()),
                 ::opencal::ConfigValidationFailed);

    // 仅 rank 0 的传输 tag 上界小于本 peer 的消息数；双方同样必须对称失败。
    std::vector<communication::MpiBlockInfo> valid_infos =
        local_infos_for_rank(all_infos, ranks, rank);
    auto transport = std::make_unique<LoopbackTransport>();
    if (rank == 0)
        transport->tag_limit = 1;
    Halo<Lattice> tag_halo;
    EXPECT_THROW(tag_halo.init(ptrs, valid_infos, std::move(transport)),
                 ::opencal::ConfigValidationFailed);
}

TEST(MpiSymmetry, HaloKeyDigestMismatchFailsOnEveryRank)
{
    const auto &mpi = ensure_mpi_environment();
    if (mpi.size() != 2)
        GTEST_SKIP() << "run this case through mpiexec -n 2";

    const int rank = mpi.rank();
    const int peer = 1 - rank;
    const std::vector<communication::HaloKeySetDigest> digest_mismatch{
        {peer, 1, rank == 0 ? 111ull : 222ull}};
    EXPECT_THROW(communication::verify_halo_key_symmetry(digest_mismatch),
                 ::opencal::ConfigValidationFailed);

    const std::vector<communication::HaloKeySetDigest> count_mismatch{
        {peer, rank == 0 ? 1u : 2u, 111ull}};
    EXPECT_THROW(communication::verify_halo_key_symmetry(count_mismatch),
                 ::opencal::ConfigValidationFailed);
}

TEST(MpiSymmetry, HaloExchangeInitFailureAgreesAcrossRanks)
{
    const auto &mpi = ensure_mpi_environment();
    if (mpi.size() != 2)
        GTEST_SKIP() << "run this case through mpiexec -n 2";

    opencal::pipeline::LocalDomain domain;
    domain.blocks.resize(1);
    opencal::SimulationAssembly sim;
    pipeline::pdf::MpiHaloExchange exchange;
    EXPECT_THROW(
        exchange.init(std::move(domain), sim, std::make_unique<LoopbackTransport>(), nullptr),
        ::opencal::ConfigValidationFailed);
}

