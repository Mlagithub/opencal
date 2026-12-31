// ============================================================================
//  test_moment_mpi_halo.cpp — moment halo plan and ghost exchange
// ============================================================================
//
//  A moment ghost node must receive the neighbour's post-collision density,
//  velocity, relaxed Pi and effective omega.  These cases fix the exchange
//  plan: duplicate direction entries for axes without a halo collapse to one
//  message per face, self-wrapping single-block periodic axes are skipped, the
//  same-rank path copies every face/edge/corner ghost cell, and cross-rank
//  tags are symmetric for both sides of a block pair.

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/pipeline/moment/moment_halo_exchange.hpp>
#include <OpenCAL/pipeline/moment_block.hpp>
#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>
#include <OpenCAL/pipeline/pdf/mpi_halo_exchange.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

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
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

    namespace core = opencal::core;
    namespace communication = opencal::communication;
    namespace pipeline = opencal::pipeline;
    namespace domain = opencal::domain;
    namespace kernel_ns = opencal::dynamics::relaxation;

    using core::Index;
    using core::real_t;
    using opencal::LatticeTag;

    constexpr real_t kRhoBlockScale = real_t(0.001);
    constexpr real_t kVelocityDirectionScale = real_t(0.01);
    constexpr real_t kVelocityBlockScale = real_t(0.0001);
    constexpr real_t kPiComponentScale = real_t(0.1);
    constexpr real_t kPiBlockScale = real_t(0.001);
    constexpr real_t kOmegaBase = real_t(0.7);
    constexpr real_t kOmegaBlockScale = real_t(0.0001);
    constexpr Index kBlockIdStride = 100;
    constexpr real_t kPackSentinel = real_t(7);
    constexpr real_t kHalf = real_t(0.5);

    template <class Lattice> using Block = opencal::pipeline::MomentBlock<Lattice, real_t, real_t>;
    template <class Lattice>
    using Halo = pipeline::moment::MomentMpiHalo<Lattice, real_t, real_t, kernel_ns::NoSgs>;

    class LoopbackTransport final : public communication::IHaloTransport
    {
      public:
        struct PendingSend
        {
            int peer_rank = 0;
            int tag = 0;
            std::vector<std::uint8_t> bytes;
            bool consumed = false;
        };
        struct PendingRecv
        {
            int peer_rank = 0;
            int tag = 0;
            void *buffer = nullptr;
            std::size_t bytes = 0;
        };

        void isend(int target_rank, const void *buf, std::size_t bytes, int tag) override
        {
            if (events != nullptr)
                events->push_back("isend");
            PendingSend pending;
            pending.peer_rank = target_rank;
            pending.tag = tag;
            pending.bytes.resize(bytes);
            if (bytes != 0)
                std::memcpy(pending.bytes.data(), buf, bytes);
            sends_.push_back(std::move(pending));
        }

        void irecv(int source_rank, void *buf, std::size_t bytes, int tag) override
        {
            if (events != nullptr)
                events->push_back("irecv");
            recvs_.push_back(PendingRecv{source_rank, tag, buf, bytes});
        }

        void wait_all() override
        {
            if (events != nullptr)
                events->push_back("wait_all");
            for (auto &recv : recvs_)
            {
                for (auto &send : sends_)
                {
                    if (send.consumed || send.peer_rank != recv.peer_rank || send.tag != recv.tag)
                        continue;
                    const std::size_t copy_bytes = std::min(send.bytes.size(), recv.bytes);
                    if (copy_bytes != 0 && recv.buffer != nullptr)
                        std::memcpy(recv.buffer, send.bytes.data(), copy_bytes);
                    if (swap_header_direction && recv.buffer != nullptr &&
                        copy_bytes >= sizeof(communication::HaloWireHeader))
                    {
                        communication::HaloWireHeader header;
                        std::memcpy(&header, recv.buffer, sizeof(header));
                        const std::uint32_t source = header.source_block;
                        header.source_block = header.destination_block;
                        header.destination_block = source;
                        std::memcpy(recv.buffer, &header, sizeof(header));
                    }
                    if (mutate_received)
                        mutate_received(recv.buffer, recv.bytes);
                    send.consumed = true;
                    break;
                }
            }
            sends_.clear();
            recvs_.clear();
        }

        bool supports_device_buffers() const override
        {
            return device_buffers;
        }

        void isend_device(int target_rank, const void *buf, std::size_t bytes, int tag) override
        {
            isend(target_rank, buf, bytes, tag);
        }

        void irecv_device(int source_rank, void *buf, std::size_t bytes, int tag) override
        {
            irecv(source_rank, buf, bytes, tag);
        }

        /// Replay a sent message as the peer would: swap the wire header's source
        /// and destination so the receiver sees neighbour -> local.
        bool device_buffers = false;
        bool swap_header_direction = true;
        std::function<void(void *, std::size_t)> mutate_received;
        int tag_limit = communication::HaloTagCodec::kDefaultTagUpperBound;
        std::vector<std::string> *events = nullptr;
        std::vector<PendingSend> sends_;
        std::vector<PendingRecv> recvs_;

        int tag_upper_bound() const override
        {
            return tag_limit;
        }
    };

    /// 只用于统计设备直传同步次数的假 codec：设备缓冲用宿主内存模拟。
    class CountingDeviceCodec final : public communication::IHaloCodec
    {
      public:
        explicit CountingDeviceCodec(int *sync_calls) : sync_calls_(sync_calls)
        {
        }

        core::Index payload_size() const override
        {
            return 1;
        }

        void pack(core::span<const core::Index> nodes, real_t *out, int /*parity*/) const override
        {
            std::fill(out, out + nodes.size(), real_t(0));
        }

        void unpack(core::span<const core::Index> /*nodes*/, const real_t * /*in*/,
                    int /*parity*/) override
        {
        }

        bool supports_device_buffers() const override
        {
            return true;
        }

        void *allocate_device_buffer(std::size_t bytes) const override
        {
            return std::malloc(bytes);
        }

        void free_device_buffer(void *buffer) const override
        {
            std::free(buffer);
        }

        void upload_device_bytes(void *device_destination, const void *host_source,
                                 std::size_t bytes) const override
        {
            if (bytes != 0)
                std::memcpy(device_destination, host_source, bytes);
        }

        void download_device_bytes(void *host_destination, const void *device_source,
                                   std::size_t bytes) const override
        {
            if (bytes != 0)
                std::memcpy(host_destination, device_source, bytes);
        }

        void synchronize_device() const override
        {
            ++(*sync_calls_);
        }

        void pack_device(core::span<const core::Index> nodes, real_t *device_out,
                         int /*parity*/) const override
        {
            std::fill(device_out, device_out + nodes.size(), real_t(1));
        }

        void unpack_device(core::span<const core::Index> /*nodes*/, const real_t * /*device_in*/,
                           int /*parity*/) override
        {
        }

      private:
        int *sync_calls_ = nullptr;
    };

    class CountingDevicePackStrategy final : public pipeline::pdf::IHaloPackStrategy
    {
      public:
        explicit CountingDevicePackStrategy(int *sync_calls) : sync_calls_(sync_calls)
        {
        }

        std::unique_ptr<communication::IHaloCodec> make_codec(
            opencal::SimulationAssembly::Distribution & /*dist*/) const override
        {
            return std::make_unique<CountingDeviceCodec>(sync_calls_);
        }

        core::Index elements_per_node(int /*Q*/, int /*D*/) const override
        {
            return 1;
        }

      private:
        int *sync_calls_ = nullptr;
    };

    template <class Lattice> real_t node_rho(Index block_id, Index n)
    {
        return real_t(1) + kRhoBlockScale * real_t(block_id * kBlockIdStride + n);
    }

    template <class Lattice> real_t node_u(Index block_id, Index n, int d)
    {
        return kVelocityDirectionScale * real_t(d + 1) +
               kVelocityBlockScale * real_t(block_id * kBlockIdStride + n);
    }

    template <class Lattice> real_t node_post_pi(Index block_id, Index n, int c)
    {
        return kPiComponentScale * real_t(c + 1) +
               kPiBlockScale * real_t(block_id * kBlockIdStride + n);
    }

    template <class Lattice> real_t node_omega(Index block_id, Index n)
    {
        return kOmegaBase + kOmegaBlockScale * real_t(block_id * kBlockIdStride + n);
    }

    template <class Lattice> void fill_initial(Block<Lattice> &block)
    {
        const Index block_id = block.block_domain.block_id();
        const Index nodes = block.block_domain.total_nodes();
        auto view = block.current_view();
        for (Index n = 0; n < nodes; ++n)
        {
            view.set_rho(n, node_rho<Lattice>(block_id, n));
            for (int d = 0; d < Lattice::D; ++d)
                view.set_u(n, d, node_u<Lattice>(block_id, n, d));
            for (int c = 0; c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                 ++c)
                block.kernel->set_post_pi(n, c, node_post_pi<Lattice>(block_id, n, c));
            block.kernel->set_effective_omega(n, node_omega<Lattice>(block_id, n));
        }
    }

    constexpr real_t kMomentOmega = real_t(1.7);
    constexpr std::uint32_t kInvalidSourceBlock = 0xFFFFFFFFu;

    template <class Lattice>
    std::unique_ptr<Block<Lattice>> make_block(const domain::BlockDomain &block_domain)
    {
        typename kernel_ns::MomentRelaxationKernel<Lattice, real_t, real_t>::Grid grid;
        grid.nx = static_cast<int>(block_domain.nx());
        grid.ny = static_cast<int>(block_domain.ny());
        grid.nz = static_cast<int>(block_domain.nz());
        grid.periodic = {false, false, false};
        std::vector<std::uint8_t> solid(static_cast<std::size_t>(block_domain.total_nodes()), 0);
        std::vector<core::SurfaceData> links;
        auto block = std::make_unique<Block<Lattice>>(block_domain, grid, std::move(solid),
                                                      std::move(links), kMomentOmega);
        fill_initial<Lattice>(*block);
        return block;
    }

    std::unique_ptr<Block<core::lattice::D3Q27>> make_d3_block(
        const domain::BlockDomain &block_domain)
    {
        return make_block<core::lattice::D3Q27>(block_domain);
    }

    struct GlobalOwner
    {
        const domain::BlockDomain *block_domain = nullptr;
        Index local_index = 0;
        bool found = false;
    };

    core::Index flat_index_for(const domain::BlockDomain &block_domain, int x, int y, int z)
    {
        return core::lattice_flat_index(core::LatticeIndex{x, y, z},
                                        static_cast<int>(block_domain.nx()),
                                        static_cast<int>(block_domain.ny()));
    }

    void find_owner(const std::vector<communication::MpiBlockInfo> &infos, int global_x,
                    int global_y, int global_z, std::size_t ignore_block, GlobalOwner &out)
    {
        for (std::size_t local_block_index = 0; local_block_index < infos.size();
             ++local_block_index)
        {
            if (local_block_index == ignore_block)
                continue;
            const auto &block_domain = infos[local_block_index].block;
            const int lx =
                global_x - static_cast<int>(block_domain.off_x()) + block_domain.halo_x();
            const int ly =
                global_y - static_cast<int>(block_domain.off_y()) + block_domain.halo_y();
            const int lz =
                global_z - static_cast<int>(block_domain.off_z()) + block_domain.halo_z();
            if (lx < static_cast<int>(block_domain.inner_x_begin()) ||
                lx >= static_cast<int>(block_domain.inner_x_end()))
                continue;
            if (ly < static_cast<int>(block_domain.inner_y_begin()) ||
                ly >= static_cast<int>(block_domain.inner_y_end()))
                continue;
            if (lz < static_cast<int>(block_domain.inner_z_begin()) ||
                lz >= static_cast<int>(block_domain.inner_z_end()))
                continue;
            out.block_domain = &block_domain;
            out.local_index = flat_index_for(block_domain, lx, ly, lz);
            out.found = true;
            return;
        }
    }

    template <class Lattice>
    void expect_ghosts_from_neighbours(const std::vector<communication::MpiBlockInfo> &infos,
                                       std::vector<std::unique_ptr<Block<Lattice>>> &blocks,
                                       int gnx, int gny, int gnz, bool expect_every_shell = true)
    {
        std::size_t face_ghosts = 0;
        std::size_t edge_ghosts = 0;
        std::size_t corner_ghosts = 0;

        for (std::size_t local_block_index = 0; local_block_index < blocks.size();
             ++local_block_index)
        {
            auto &block = *blocks[local_block_index];
            const auto &block_domain = block.block_domain;
            const Index block_id = block_domain.block_id();
            auto view = block.current_view();
            const domain::GridGeometry local_grid(block_domain.nx(), block_domain.ny(),
                                                  block_domain.nz());
            const domain::GridGeometry global_grid(gnx, gny, gnz);
            const domain::BlockGeometry geometry(block_domain, global_grid);
            for (Index n = 0; n < block_domain.total_nodes(); ++n)
            {
                const core::LatticeIndex memory_cell = local_grid.coords(n);
                const int lx = memory_cell.x;
                const int ly = memory_cell.y;
                const int lz = memory_cell.z;
                const bool inner_x = lx >= static_cast<int>(block_domain.inner_x_begin()) &&
                                     lx < static_cast<int>(block_domain.inner_x_end());
                const bool inner_y = ly >= static_cast<int>(block_domain.inner_y_begin()) &&
                                     ly < static_cast<int>(block_domain.inner_y_end());
                const bool inner_z = lz >= static_cast<int>(block_domain.inner_z_begin()) &&
                                     lz < static_cast<int>(block_domain.inner_z_end());
                const int ghost_axes = (inner_x ? 0 : 1) + (inner_y ? 0 : 1) + (inner_z ? 0 : 1);
                if (ghost_axes == 0)
                {
                    EXPECT_EQ(view.rho(n), node_rho<Lattice>(block_id, n));
                    continue;
                }
                const core::LatticeIndex global_cell = geometry.to_global(memory_cell);
                const int global_x = global_cell.x;
                const int global_y = global_cell.y;
                const int global_z = global_cell.z;
                if (global_x < 0 || global_x >= gnx || global_y < 0 || global_y >= gny ||
                    global_z < 0 || global_z >= gnz)
                    continue;
                GlobalOwner owner;
                find_owner(infos, global_x, global_y, global_z, local_block_index, owner);
                if (!owner.found)
                    continue;

                const auto &owner_domain = *owner.block_domain;
                const Index owner_id = owner_domain.block_id();
                const Index owner_node = owner.local_index;
                EXPECT_EQ(view.rho(n), node_rho<Lattice>(owner_id, owner_node))
                    << "block " << block_id << " node " << n;
                for (int d = 0; d < Lattice::D; ++d)
                    EXPECT_EQ(view.u(n, d), node_u<Lattice>(owner_id, owner_node, d))
                        << "block " << block_id << " node " << n << " d " << d;
                for (int c = 0; c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                     ++c)
                    EXPECT_EQ(block.kernel->post_pi(n, c),
                              node_post_pi<Lattice>(owner_id, owner_node, c))
                        << "block " << block_id << " node " << n << " c " << c;
                EXPECT_EQ(block.kernel->effective_omega(n),
                          node_omega<Lattice>(owner_id, owner_node))
                    << "block " << block_id << " node " << n;
                if (ghost_axes == 1)
                    ++face_ghosts;
                else if (ghost_axes == 2)
                    ++edge_ghosts;
                else
                    ++corner_ghosts;
            }
        }
        EXPECT_GT(face_ghosts, 0u);
        if (expect_every_shell)
        {
            EXPECT_GT(edge_ghosts, 0u);
            EXPECT_GT(corner_ghosts, 0u);
        }
    }

#ifdef OPENCAL_ENABLE_MPI

    const communication::MpiGuard &ensure_mpi_environment()
    {
        static communication::MpiEnvironment environment;
        return communication::MpiGuard::instance();
    }

    std::vector<communication::MpiBlockInfo> local_infos_for_rank(
        const std::vector<communication::MpiBlockInfo> &all,
        const std::vector<std::vector<Index>> &rank_to_blocks, int rank)
    {
        std::vector<communication::MpiBlockInfo> local;
        for (const Index block_id : rank_to_blocks[static_cast<std::size_t>(rank)])
        {
            for (const auto &info : all)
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

#endif

} // namespace

#ifdef OPENCAL_ENABLE_MPI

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

namespace
{

    constexpr real_t kSerialRhoBase = real_t(1);
    constexpr real_t kSerialRhoStep = real_t(0.001);
    constexpr real_t kSerialVelocityBase = real_t(0.01);
    constexpr real_t kSerialVelocityStep = real_t(0.0001);
    constexpr real_t kSerialMomentBase = real_t(0.1);
    constexpr real_t kSerialMomentStep = real_t(0.001);
    constexpr real_t kSerialOmegaBase = real_t(0.7);
    constexpr real_t kSerialOmegaStep = real_t(0.0001);
    constexpr real_t kGhostRhoSentinel = real_t(-123);
    constexpr real_t kGhostVelocitySentinel = real_t(-7);
    constexpr real_t kGhostMomentSentinel = real_t(-5);
    constexpr real_t kGhostOmegaSentinel = real_t(-3);
    constexpr int kSerialStrideY = 5;
    constexpr int kSerialStrideZ = 25;
    constexpr int kSerialVelocityStrideY = 3;
    constexpr int kSerialVelocityStrideZ = 7;
    constexpr int kSerialMomentStride = 11;

    real_t serial_rho(const core::LatticeIndex &cell)
    {
        const int position = cell.x + kSerialStrideY * cell.y + kSerialStrideZ * cell.z;
        return kSerialRhoBase + kSerialRhoStep * static_cast<real_t>(position);
    }

    real_t serial_velocity(const core::LatticeIndex &cell, int component)
    {
        const int position =
            cell.x + kSerialVelocityStrideY * cell.y + kSerialVelocityStrideZ * cell.z;
        return kSerialVelocityBase * static_cast<real_t>(component + 1) +
               kSerialVelocityStep * static_cast<real_t>(position);
    }

    real_t serial_moment(const core::LatticeIndex &cell, int component)
    {
        const int position = cell.x + kSerialStrideY * cell.y + kSerialStrideZ * cell.z;
        return kSerialMomentBase * static_cast<real_t>(component + 1) +
               kSerialMomentStep * static_cast<real_t>(position);
    }

    real_t serial_omega(const core::LatticeIndex &cell)
    {
        const int position =
            cell.x + kSerialVelocityStrideY * cell.y + kSerialVelocityStrideZ * cell.z;
        return kSerialOmegaBase + kSerialOmegaStep * static_cast<real_t>(position);
    }

    bool is_inner_memory_cell(const domain::BlockDomain &block_domain,
                              const core::LatticeIndex &cell)
    {
        return cell.x >= static_cast<int>(block_domain.inner_x_begin()) &&
               cell.x < static_cast<int>(block_domain.inner_x_end()) &&
               cell.y >= static_cast<int>(block_domain.inner_y_begin()) &&
               cell.y < static_cast<int>(block_domain.inner_y_end()) &&
               cell.z >= static_cast<int>(block_domain.inner_z_begin()) &&
               cell.z < static_cast<int>(block_domain.inner_z_end());
    }

    template <class Lattice>
    void initialize_moment_serial_field(std::vector<std::unique_ptr<Block<Lattice>>> &blocks,
                                        const domain::GridGeometry &global_grid)
    {
        for (auto &owned_block : blocks)
        {
            const auto &block_domain = owned_block->block_domain;
            const domain::GridGeometry local_grid(block_domain.nx(), block_domain.ny(),
                                                  block_domain.nz());
            const domain::BlockGeometry geometry(block_domain, global_grid);
            auto view = owned_block->current_view();
            for (Index node = 0; node < block_domain.total_nodes(); ++node)
            {
                const core::LatticeIndex memory_cell = local_grid.coords(node);
                const core::LatticeIndex global_cell = geometry.to_global(memory_cell);
                const bool inner = is_inner_memory_cell(block_domain, memory_cell);
                if (inner)
                {
                    view.set_rho(node, serial_rho(global_cell));
                    for (int d = 0; d < Lattice::D; ++d)
                        view.set_u(node, d, serial_velocity(global_cell, d));
                    for (int c = 0;
                         c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi; ++c)
                        owned_block->kernel->set_post_pi(node, c, serial_moment(global_cell, c));
                    owned_block->kernel->set_effective_omega(node, serial_omega(global_cell));
                }
                else
                {
                    view.set_rho(node, kGhostRhoSentinel);
                    for (int d = 0; d < Lattice::D; ++d)
                        view.set_u(node, d, kGhostVelocitySentinel + static_cast<real_t>(d));
                    for (int c = 0;
                         c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi; ++c)
                        owned_block->kernel->set_post_pi(node, c, kGhostMomentSentinel);
                    owned_block->kernel->set_effective_omega(node, kGhostOmegaSentinel);
                }
            }
        }
    }

    template <class Lattice>
    void expect_moment_serial_field(std::vector<std::unique_ptr<Block<Lattice>>> &blocks,
                                    const domain::GridGeometry &global_grid, const char *label)
    {
        std::size_t verified_ghosts = 0;
        for (auto &owned_block : blocks)
        {
            const auto &block_domain = owned_block->block_domain;
            const domain::GridGeometry local_grid(block_domain.nx(), block_domain.ny(),
                                                  block_domain.nz());
            const domain::BlockGeometry geometry(block_domain, global_grid);
            auto view = owned_block->current_view();
            for (Index node = 0; node < block_domain.total_nodes(); ++node)
            {
                const core::LatticeIndex memory_cell = local_grid.coords(node);
                const bool inner = is_inner_memory_cell(block_domain, memory_cell);
                const core::LatticeIndex global_cell = geometry.to_global(memory_cell);
                if (!inner && !global_grid.box().contains(global_cell))
                    continue;
                if (!inner)
                    ++verified_ghosts;
                EXPECT_EQ(view.rho(node), serial_rho(global_cell))
                    << label << " block " << block_domain.block_id() << " node " << node;
                for (int d = 0; d < Lattice::D; ++d)
                    EXPECT_EQ(view.u(node, d), serial_velocity(global_cell, d))
                        << label << " block " << block_domain.block_id() << " node " << node
                        << " d " << d;
                for (int c = 0; c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                     ++c)
                    EXPECT_EQ(owned_block->kernel->post_pi(node, c), serial_moment(global_cell, c))
                        << label << " block " << block_domain.block_id() << " node " << node
                        << " c " << c;
                EXPECT_EQ(owned_block->kernel->effective_omega(node), serial_omega(global_cell))
                    << label << " block " << block_domain.block_id() << " node " << node;
            }
        }
        EXPECT_GT(verified_ghosts, 0u) << label;
    }

    void prepare_pdf_simulation(opencal::SimulationAssembly &sim,
                                const std::vector<communication::MpiBlockInfo> &local_infos,
                                LatticeTag tag)
    {
        sim.blocks.clear();
        sim.blocks.reserve(local_infos.size());
        for (const auto &info : local_infos)
        {
            sim.blocks.emplace_back();
            auto &state = sim.blocks.back();
            state.nx = info.block.nx();
            state.ny = info.block.ny();
            state.nz = info.block.nz();
            state.per_x = info.block.per_x();
            state.per_y = info.block.per_y();
            state.per_z = info.block.per_z();
            state.info = info;
            state.distributed = true;
            state.add_fluid_distribution("f", tag, /*has_force=*/false, /*has_macro=*/true);
        }
    }

    template <class Lattice>
    void fill_pdf_serial_field(opencal::SimulationAssembly &sim,
                               const std::vector<communication::MpiBlockInfo> &local_infos,
                               const domain::GridGeometry &global_grid)
    {
        constexpr real_t kPdfBase = real_t(0.5);
        constexpr real_t kPdfStep = real_t(0.0001);
        constexpr real_t kPdfGhostSentinel = real_t(-99);
        constexpr int kPdfPositionStrideY = 3;
        constexpr int kPdfPositionStrideZ = 7;
        constexpr int kPdfComponentStride = 17;
        constexpr int kPdfParity = 0;
        for (std::size_t block_index = 0; block_index < local_infos.size(); ++block_index)
        {
            const auto &block_domain = local_infos[block_index].block;
            const domain::GridGeometry local_grid(block_domain.nx(), block_domain.ny(),
                                                  block_domain.nz());
            const domain::BlockGeometry geometry(block_domain, global_grid);
            auto &pdfs = sim.blocks[block_index].distributions.front().pdf_view<Lattice>();
            for (Index node = 0; node < block_domain.total_nodes(); ++node)
            {
                const core::LatticeIndex memory_cell = local_grid.coords(node);
                const bool inner = is_inner_memory_cell(block_domain, memory_cell);
                const core::LatticeIndex global_cell = geometry.to_global(memory_cell);
                for (int q = 0; q < Lattice::Q; ++q)
                {
                    if (!inner)
                    {
                        pdfs.f(node, q, kPdfParity) = kPdfGhostSentinel;
                        continue;
                    }
                    const int position = global_cell.x + kPdfPositionStrideY * global_cell.y +
                                         kPdfPositionStrideZ * global_cell.z;
                    pdfs.f(node, q, kPdfParity) =
                        kPdfBase +
                        kPdfStep * static_cast<real_t>(position * kPdfComponentStride + q);
                }
            }
        }
    }

    template <class Lattice>
    void expect_pdf_serial_field(opencal::SimulationAssembly &sim,
                                 const std::vector<communication::MpiBlockInfo> &local_infos,
                                 const domain::GridGeometry &global_grid, const char *label)
    {
        constexpr real_t kPdfBase = real_t(0.5);
        constexpr real_t kPdfStep = real_t(0.0001);
        constexpr int kPdfPositionStrideY = 3;
        constexpr int kPdfPositionStrideZ = 7;
        constexpr int kPdfComponentStride = 17;
        constexpr int kPdfParity = 0;
        std::size_t verified_ghosts = 0;
        for (std::size_t block_index = 0; block_index < local_infos.size(); ++block_index)
        {
            const auto &block_domain = local_infos[block_index].block;
            const domain::GridGeometry local_grid(block_domain.nx(), block_domain.ny(),
                                                  block_domain.nz());
            const domain::BlockGeometry geometry(block_domain, global_grid);
            auto &pdfs = sim.blocks[block_index].distributions.front().pdf_view<Lattice>();
            for (Index node = 0; node < block_domain.total_nodes(); ++node)
            {
                const core::LatticeIndex memory_cell = local_grid.coords(node);
                const bool inner = is_inner_memory_cell(block_domain, memory_cell);
                const core::LatticeIndex global_cell = geometry.to_global(memory_cell);
                if (!inner && !global_grid.box().contains(global_cell))
                    continue;
                if (!inner)
                    ++verified_ghosts;
                for (int q = 0; q < Lattice::Q; ++q)
                {
                    const int position = global_cell.x + kPdfPositionStrideY * global_cell.y +
                                         kPdfPositionStrideZ * global_cell.z;
                    const real_t expected =
                        kPdfBase +
                        kPdfStep * static_cast<real_t>(position * kPdfComponentStride + q);
                    EXPECT_EQ(pdfs.f(node, q, kPdfParity), expected)
                        << label << " block " << block_domain.block_id() << " node " << node
                        << " q " << q;
                }
            }
        }
        EXPECT_GT(verified_ghosts, 0u) << label;
    }

    template <class Lattice>
    void build_moment_blocks_from_infos(const std::vector<communication::MpiBlockInfo> &local_infos,
                                        std::vector<std::unique_ptr<Block<Lattice>>> &blocks,
                                        std::vector<Block<Lattice> *> &ptrs)
    {
        blocks.clear();
        ptrs.clear();
        blocks.reserve(local_infos.size());
        ptrs.reserve(local_infos.size());
        for (const auto &info : local_infos)
        {
            blocks.push_back(make_block<Lattice>(info.block));
            ptrs.push_back(blocks.back().get());
        }
    }

    template <class Lattice>
    void run_moment_real_exchange(const std::vector<std::vector<Index>> &ranks,
                                  std::array<int, 3> block_counts, Index gnx, Index gny, Index gnz,
                                  bool periodic_x, bool periodic_y, bool periodic_z,
                                  int expected_ranks, const char *label)
    {
        const auto &mpi = ensure_mpi_environment();
        if (mpi.size() != expected_ranks)
        {
            GTEST_SKIP() << "run through mpiexec -n " << expected_ranks;
        }
        domain::BlockDecompositionSpec spec;
        spec.blocks = block_counts;
        spec.halo_radius = 1;
        spec.per_x = periodic_x;
        spec.per_y = periodic_y;
        spec.per_z = periodic_z;
        auto forest = domain::DomainDecomposer::generate_uniform(gnx, gny, gnz, spec);
        const auto all_infos =
            communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q27);
        const auto local_infos = local_infos_for_rank(all_infos, ranks, mpi.rank());
        ASSERT_FALSE(local_infos.empty());

        std::vector<std::unique_ptr<Block<Lattice>>> blocks;
        std::vector<Block<Lattice> *> ptrs;
        build_moment_blocks_from_infos<Lattice>(local_infos, blocks, ptrs);
        const domain::GridGeometry global_grid(gnx, gny, gnz, periodic_x, periodic_y, periodic_z);
        initialize_moment_serial_field<Lattice>(blocks, global_grid);

        Halo<Lattice> halo;
        auto transport = communication::create_transport(local_infos);
        ASSERT_NE(transport, nullptr);
        ASSERT_NO_THROW(halo.init(ptrs, local_infos, std::move(transport)));
        ASSERT_NO_THROW(halo.begin(blocks));
        ASSERT_NO_THROW(halo.end(blocks));
        expect_moment_serial_field<Lattice>(blocks, global_grid, label);
    }

    template <class Lattice>
    void run_pdf_real_exchange(const std::vector<std::vector<Index>> &ranks,
                               std::array<int, 3> block_counts, Index gnx, Index gny, Index gnz,
                               bool periodic_x, bool periodic_y, bool periodic_z,
                               int expected_ranks, LatticeTag tag, const char *label)
    {
        const auto &mpi = ensure_mpi_environment();
        if (mpi.size() != expected_ranks)
        {
            GTEST_SKIP() << "run through mpiexec -n " << expected_ranks;
        }
        domain::BlockDecompositionSpec spec;
        spec.blocks = block_counts;
        spec.halo_radius = 1;
        spec.per_x = periodic_x;
        spec.per_y = periodic_y;
        spec.per_z = periodic_z;
        auto forest = domain::DomainDecomposer::generate_uniform(gnx, gny, gnz, spec);
        const auto all_infos = communication::HaloTopologyBuilder::build(forest, ranks, tag);
        const auto local_infos = local_infos_for_rank(all_infos, ranks, mpi.rank());
        ASSERT_FALSE(local_infos.empty());

        const domain::GridGeometry global_grid(gnx, gny, gnz, periodic_x, periodic_y, periodic_z);
        opencal::pipeline::LocalDomain local_domain;
        local_domain.blocks = local_infos;
        opencal::SimulationAssembly sim;
        prepare_pdf_simulation(sim, local_infos, tag);
        fill_pdf_serial_field<Lattice>(sim, local_infos, global_grid);

        pipeline::pdf::MpiHaloExchange exchange;
        auto transport = communication::create_transport(local_infos);
        ASSERT_NE(transport, nullptr);
        ASSERT_NO_THROW(exchange.init(std::move(local_domain), sim, std::move(transport),
                                      std::make_unique<pipeline::pdf::FullPdfPack>()));
        ASSERT_NO_THROW(exchange.begin(0));
        ASSERT_NO_THROW(exchange.end());
        expect_pdf_serial_field<Lattice>(sim, local_infos, global_grid, label);
    }

} // namespace

TEST(MpiRealTwo, MomentPeriodicCrossRankAndLocalCopy)
{
    run_moment_real_exchange<core::lattice::D3Q27>({{0, 2}, {1, 3}}, {2, 2, 1}, 4, 4, 2,
                                                   /*periodic_x=*/true, /*periodic_y=*/false,
                                                   /*periodic_z=*/false, 2, "moment-two-rank");
}

TEST(MpiRealTwo, PdfD2Q9CrossRank)
{
    run_pdf_real_exchange<core::lattice::D2Q9>({{0}, {1}}, {2, 1, 1}, 4, 2, 1,
                                               /*periodic_x=*/false, /*periodic_y=*/false,
                                               /*periodic_z=*/false, 2, LatticeTag::D2Q9,
                                               "pdf-d2q9");
}

TEST(MpiRealTwo, PdfD3Q19CrossRankAndLocalCopy)
{
    run_pdf_real_exchange<core::lattice::D3Q19>({{0, 2}, {1, 3}}, {2, 2, 1}, 4, 4, 2,
                                                /*periodic_x=*/true, /*periodic_y=*/false,
                                                /*periodic_z=*/false, 2, LatticeTag::D3Q19,
                                                "pdf-d3q19");
}

TEST(MpiRealFour, MomentPeriodicCorners)
{
    run_moment_real_exchange<core::lattice::D3Q27>({{0}, {1}, {2}, {3}}, {2, 2, 1}, 4, 4, 2,
                                                   /*periodic_x=*/true, /*periodic_y=*/true,
                                                   /*periodic_z=*/false, 4, "moment-four-rank");
}

TEST(MpiRealFour, PdfD3Q19PeriodicCorners)
{
    run_pdf_real_exchange<core::lattice::D3Q19>(
        {{0}, {1}, {2}, {3}}, {2, 2, 1}, 4, 4, 2, /*periodic_x=*/true, /*periodic_y=*/true,
        /*periodic_z=*/false, 4, LatticeTag::D3Q19, "pdf-four-rank");
}

#endif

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

namespace
{

    class RecordingDeviceHalo final : public opencal::scheme::IMomentDeviceHalo
    {
      public:
        explicit RecordingDeviceHalo(std::size_t payload) : payload_(payload)
        {
        }

        void pack_block_halo(int block_index, const Index *nodes, Index count,
                             real_t *buffer) override
        {
            pack_blocks.push_back(block_index);
            pack_nodes.emplace_back(nodes, nodes + count);
            for (Index i = 0; i < count * static_cast<Index>(payload_); ++i)
                buffer[i] = kPackSentinel;
        }

        void unpack_block_halo(int block_index, const Index *nodes, Index count,
                               const real_t *buffer) override
        {
            unpack_blocks.push_back(block_index);
            unpack_nodes.emplace_back(nodes, nodes + count);
            EXPECT_NE(buffer, nullptr);
        }

        std::size_t payload_ = 0;
        std::vector<int> pack_blocks;
        std::vector<int> unpack_blocks;
        std::vector<std::vector<Index>> pack_nodes;
        std::vector<std::vector<Index>> unpack_nodes;
    };

    /// 用宿主内存模拟设备缓冲的 halo 后端：接口语义与真实设备一致，用来
    /// 在无 GPU 构建里验证设备直传分支的路由与结果。
    class HostBackedDeviceHalo final : public opencal::scheme::IMomentDeviceHalo
    {
      public:
        using Lattice = core::lattice::D3Q27;
        using block_t = Block<Lattice>;
        using pack_t = pipeline::moment::MomentHaloPack<Lattice, real_t, real_t, kernel_ns::NoSgs>;

        explicit HostBackedDeviceHalo(std::vector<block_t *> blocks) : blocks_(std::move(blocks))
        {
        }

        bool supports_device_buffers() const override
        {
            return true;
        }

        void *allocate_device_buffer(std::size_t bytes) override
        {
            if (fail_alloc)
                return nullptr;
            return std::malloc(bytes);
        }

        void free_device_buffer(void *buffer) override
        {
            std::free(buffer);
        }

        void upload_device_bytes(void *device_destination, const void *host_source,
                                 std::size_t bytes) override
        {
            if (bytes != 0)
                std::memcpy(device_destination, host_source, bytes);
        }

        void download_device_bytes(void *host_destination, const void *device_source,
                                   std::size_t bytes) override
        {
            if (bytes != 0)
                std::memcpy(host_destination, device_source, bytes);
        }

        void pack_block_halo(int block_index, const Index *nodes, Index count,
                             real_t *buffer) override
        {
            pack_block_halo_device(block_index, nodes, count, buffer);
        }

        void unpack_block_halo(int block_index, const Index *nodes, Index count,
                               const real_t *buffer) override
        {
            unpack_block_halo_device(block_index, nodes, count, buffer);
        }

        void pack_block_halo_device(int block_index, const Index *nodes, Index count,
                                    void *device_buffer) override
        {
            block_t &block = *blocks_[static_cast<std::size_t>(block_index)];
            auto current = block.current_view();
            pack_t::pack(current, *block.kernel,
                         core::span<const Index>(nodes, static_cast<std::size_t>(count)),
                         core::span<real_t>(static_cast<real_t *>(device_buffer),
                                            static_cast<std::size_t>(count) * payload_size()));
        }

        void unpack_block_halo_device(int block_index, const Index *nodes, Index count,
                                      const void *device_buffer) override
        {
            block_t &block = *blocks_[static_cast<std::size_t>(block_index)];
            auto current = block.current_view();
            pack_t::unpack(
                current, *block.kernel,
                core::span<const Index>(nodes, static_cast<std::size_t>(count)),
                core::span<const real_t>(static_cast<const real_t *>(device_buffer),
                                         static_cast<std::size_t>(count) * payload_size()));
        }

        void synchronize_halo_streams() override
        {
            ++sync_calls;
        }

        int sync_calls = 0;
        bool fail_alloc = false;

        static constexpr std::size_t payload_size()
        {
            return pack_t::payload_size;
        }

      private:
        std::vector<block_t *> blocks_;
    };

} // namespace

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
