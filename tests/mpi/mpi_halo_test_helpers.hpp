#pragma once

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
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

// Undefine conflicting assertor macros so gtest can define them cleanly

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






#endif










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



















