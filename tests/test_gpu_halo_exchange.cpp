// ============================================================================
//  test_gpu_halo_exchange.cpp — device-buffer halo exchange against host staging
// ============================================================================
//
//  验证设备指针直传路径与宿主中转路径产生逐位相同的 ghost 状态，并确认
//  独立 halo 流不会改变交换结果。设备直传路径用回环假传输模拟对端：发送时
//  把设备缓冲拷回宿主保存，接收时交换消息头方向再写回设备缓冲。

#include <OpenCAL/communication/halo_tag_codec.hpp>
#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/pipeline/moment/moment_halo_exchange.hpp>
#include <OpenCAL/pipeline/moment_block.hpp>
#include <OpenCAL/pipeline/pdf/mpi_halo_exchange.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <gtest/gtest.h>

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/communication/gpu_halo_stream.hpp>
#include <OpenCAL/pipeline/pdf/gpu_halo_codec.hpp>
#include <OpenCAL/pipeline/simulation.hpp>

#include <paramweave/parameter.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace opencal
{
    namespace
    {
        namespace communication = opencal::communication;
        namespace pipeline = opencal::pipeline;
        namespace core = opencal::core;
        namespace domain = opencal::domain;
        namespace kernel_ns = opencal::dynamics::relaxation;

        using core::Index;
        using core::real_t;

        void cuda_check(cudaError_t status, const char *what)
        {
            if (status != cudaSuccess)
                throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
        }

        bool has_cuda_device()
        {
            int count = 0;
            return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
        }

        /// 回环传输：对端就是本进程。设备直传模式在独立非阻塞传输流上异步
        /// 搬运设备缓冲，不与 halo 流建立隐式同步，缺失的流同步会暴露成竞态。
        class DeviceLoopbackTransport final : public communication::IHaloTransport
        {
          public:
            explicit DeviceLoopbackTransport(bool device_aware) : device_aware_(device_aware)
            {
                cuda_check(cudaStreamCreateWithFlags(&transfer_stream_, cudaStreamNonBlocking),
                           "create loopback transfer stream");
            }

            ~DeviceLoopbackTransport() override
            {
                if (transfer_stream_ != nullptr)
                {
                    cudaStreamSynchronize(transfer_stream_);
                    cudaStreamDestroy(transfer_stream_);
                }
            }

            DeviceLoopbackTransport(const DeviceLoopbackTransport &) = delete;
            DeviceLoopbackTransport &operator=(const DeviceLoopbackTransport &) = delete;

            bool supports_device_buffers() const override
            {
                return device_aware_;
            }

            void isend(int target_rank, const void *buf, std::size_t bytes, int tag) override
            {
                record("isend");
                store_host_send(target_rank, tag, buf, bytes);
            }

            void irecv(int source_rank, void *buf, std::size_t bytes, int tag) override
            {
                record("irecv");
                recvs_.push_back(Recv{source_rank, tag, buf, bytes, false});
            }

            void isend_device(int target_rank, const void *buf, std::size_t bytes, int tag) override
            {
                record("isend_device");
                Send send;
                send.peer_rank = target_rank;
                send.tag = tag;
                send.device_pointer = buf;
                send.bytes = bytes;
                send.device = true;
                sends_.push_back(std::move(send));
            }

            void irecv_device(int source_rank, void *buf, std::size_t bytes, int tag) override
            {
                record("irecv_device");
                recvs_.push_back(Recv{source_rank, tag, buf, bytes, true});
            }

            void wait_all() override
            {
                record("wait_all");
                for (auto &recv : recvs_)
                {
                    for (auto &send : sends_)
                    {
                        if (send.consumed || send.peer_rank != recv.peer_rank ||
                            send.tag != recv.tag)
                            continue;
                        std::vector<std::uint8_t> payload(send.bytes);
                        if (send.bytes != 0)
                        {
                            if (send.device)
                            {
                                cuda_check(cudaMemcpyAsync(payload.data(), send.device_pointer,
                                                           send.bytes, cudaMemcpyDeviceToHost,
                                                           transfer_stream_),
                                           "loopback read device send buffer");
                                cuda_check(cudaStreamSynchronize(transfer_stream_),
                                           "loopback transfer stream sync");
                            }
                            else
                            {
                                std::memcpy(payload.data(), send.host_bytes.data(), send.bytes);
                            }
                        }
                        if (payload.size() >= sizeof(communication::HaloWireHeader))
                        {
                            communication::HaloWireHeader header;
                            std::memcpy(&header, payload.data(), sizeof(header));
                            const std::uint32_t source = header.source_block;
                            header.source_block = header.destination_block;
                            header.destination_block = source;
                            std::memcpy(payload.data(), &header, sizeof(header));
                        }
                        const std::size_t copy_bytes = std::min(payload.size(), recv.bytes);
                        if (copy_bytes != 0)
                        {
                            if (recv.device)
                            {
                                cuda_check(cudaMemcpyAsync(recv.buffer, payload.data(), copy_bytes,
                                                           cudaMemcpyHostToDevice,
                                                           transfer_stream_),
                                           "loopback write device receive buffer");
                                cuda_check(cudaStreamSynchronize(transfer_stream_),
                                           "loopback transfer stream sync");
                            }
                            else
                            {
                                std::memcpy(recv.buffer, payload.data(), copy_bytes);
                            }
                        }
                        send.consumed = true;
                        break;
                    }
                }
                sends_.clear();
                recvs_.clear();
            }

            std::vector<std::string> *events = nullptr;

          private:
            struct Send
            {
                int peer_rank = 0;
                int tag = 0;
                std::vector<std::uint8_t> host_bytes;
                const void *device_pointer = nullptr;
                std::size_t bytes = 0;
                bool device = false;
                bool consumed = false;
            };
            struct Recv
            {
                int peer_rank = 0;
                int tag = 0;
                void *buffer = nullptr;
                std::size_t bytes = 0;
                bool device = false;
            };

            void record(const char *event)
            {
                if (events != nullptr)
                    events->push_back(event);
            }

            void store_host_send(int peer_rank, int tag, const void *buf, std::size_t bytes)
            {
                Send send;
                send.peer_rank = peer_rank;
                send.tag = tag;
                send.bytes = bytes;
                send.host_bytes.resize(bytes);
                if (bytes != 0)
                    std::memcpy(send.host_bytes.data(), buf, bytes);
                sends_.push_back(std::move(send));
            }

            bool device_aware_ = false;
            cudaStream_t transfer_stream_ = nullptr;
            std::vector<Send> sends_;
            std::vector<Recv> recvs_;
        };

        struct PdfBuffers
        {
            std::vector<real_t> pdf;
            std::vector<real_t> macro;
        };

        PdfBuffers run_pdf_exchange(bool device_aware, bool use_halo_stream)
        {
            using Lattice = core::lattice::D3Q19;
            domain::BlockDecompositionSpec spec;
            spec.blocks = {2, 1, 1};
            spec.halo_radius = 1;
            auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
            std::vector<std::vector<Index>> ranks{{0}, {1}};
            auto infos =
                communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q19);
            EXPECT_EQ(infos.size(), 2u);
            EXPECT_FALSE(infos[0].communication_halos.empty());

            pipeline::LocalDomain local_domain;
            local_domain.blocks.push_back(infos[0]);

            SimulationAssembly sim;
            sim.blocks.emplace_back();
            sim.block().nx = infos[0].block.nx();
            sim.block().ny = infos[0].block.ny();
            sim.block().nz = infos[0].block.nz();
            sim.block().info = infos[0];
            sim.block().distributed = true;
            auto &dist = sim.block().add_fluid_distribution(
                "f", LatticeTag::D3Q19, /*has_force=*/false, /*has_macro=*/true);

            auto &view = dist.pdf_view<Lattice>();
            const Index nodes = infos[0].block.total_nodes();
            for (Index n = 0; n < nodes; ++n)
            {
                for (int q = 0; q < Lattice::Q; ++q)
                {
                    view.write(n, q, 0) = real_t(1) + real_t(0.01) * static_cast<real_t>(q) +
                                          real_t(0.001) * static_cast<real_t>(n);
                }
            }
            for (Index n = 0; n < nodes; ++n)
            {
                dist.macro_view->rho(n) = real_t(1) + real_t(0.001) * static_cast<real_t>(n);
                dist.macro_view->ux(n) = real_t(0.01);
                dist.macro_view->uy(n) = real_t(-0.02);
                dist.macro_view->uz(n) = real_t(0.03);
            }

            cuda_check(cudaSetDevice(0), "select device");
            const std::size_t pdf_bytes =
                static_cast<std::size_t>(nodes) *
                static_cast<std::size_t>(dist.pdf_storage()->num_components()) * sizeof(real_t);
            const std::size_t macro_bytes = static_cast<std::size_t>(nodes) * 4 * sizeof(real_t);
            real_t *device_pdf = nullptr;
            real_t *device_macro = nullptr;
            cuda_check(cudaMalloc(&device_pdf, pdf_bytes), "allocate device pdf");
            cuda_check(cudaMalloc(&device_macro, macro_bytes), "allocate device macro");
            cuda_check(cudaMemcpy(device_pdf, dist.pdf_storage()->data(), pdf_bytes,
                                  cudaMemcpyHostToDevice),
                       "upload device pdf");
            cuda_check(cudaMemcpy(device_macro, dist.macro_storage->data(), macro_bytes,
                                  cudaMemcpyHostToDevice),
                       "upload device macro");

            cudaStream_t compute_stream = nullptr;
            cuda_check(cudaStreamCreate(&compute_stream), "create compute stream");
            std::shared_ptr<communication::GpuHaloStream> halo_stream;
            if (use_halo_stream)
            {
                halo_stream = std::make_shared<communication::GpuHaloStream>();
                halo_stream->create(0);
            }

            PdfBuffers result;
            result.pdf.resize(pdf_bytes / sizeof(real_t));
            result.macro.resize(macro_bytes / sizeof(real_t));
            {
                pipeline::pdf::GpuHaloBinding binding;
                binding.dist = &dist;
                binding.device_id = 0;
                binding.stream = compute_stream;
                binding.halo = halo_stream;
                binding.d_pdf = device_pdf;
                binding.d_macro = device_macro;
                binding.num_nodes = nodes;
                binding.q = dist.q();

                std::vector<pipeline::pdf::GpuHaloBinding> bindings;
                bindings.push_back(binding);
                auto strategy =
                    std::make_unique<pipeline::pdf::GpuHaloPackStrategy>(std::move(bindings));
                auto transport = std::make_unique<DeviceLoopbackTransport>(device_aware);

                pipeline::pdf::MpiHaloExchange exchange;
                exchange.init(std::move(local_domain), sim, std::move(transport),
                              std::move(strategy));
                EXPECT_EQ(exchange.uses_device_transfer(), device_aware);
                exchange.begin(0);
                exchange.end();
                cuda_check(cudaStreamSynchronize(compute_stream), "sync compute stream");
            }

            cuda_check(cudaMemcpy(result.pdf.data(), device_pdf, pdf_bytes, cudaMemcpyDeviceToHost),
                       "download device pdf");
            cuda_check(
                cudaMemcpy(result.macro.data(), device_macro, macro_bytes, cudaMemcpyDeviceToHost),
                "download device macro");
            cudaFree(device_pdf);
            cudaFree(device_macro);
            cudaStreamDestroy(compute_stream);
            halo_stream.reset();
            return result;
        }

        TEST(GpuHaloExchange, PdfDeviceTransferMatchesHostStagingBitwise)
        {
            if (!has_cuda_device())
                GTEST_SKIP() << "no CUDA device is available";

            const PdfBuffers host = run_pdf_exchange(/*device_aware=*/false,
                                                     /*use_halo_stream=*/true);
            const PdfBuffers host_legacy = run_pdf_exchange(/*device_aware=*/false,
                                                            /*use_halo_stream=*/false);
            const PdfBuffers device = run_pdf_exchange(/*device_aware=*/true,
                                                       /*use_halo_stream=*/true);
            ASSERT_EQ(host.pdf.size(), device.pdf.size());
            ASSERT_EQ(host.macro.size(), device.macro.size());
            EXPECT_EQ(std::memcmp(host.pdf.data(), host_legacy.pdf.data(),
                                  host.pdf.size() * sizeof(real_t)),
                      0);
            EXPECT_EQ(std::memcmp(host.macro.data(), host_legacy.macro.data(),
                                  host.macro.size() * sizeof(real_t)),
                      0);
            EXPECT_EQ(
                std::memcmp(host.pdf.data(), device.pdf.data(), host.pdf.size() * sizeof(real_t)),
                0);
            EXPECT_EQ(std::memcmp(host.macro.data(), device.macro.data(),
                                  host.macro.size() * sizeof(real_t)),
                      0);
        }

        PdfBuffers run_pdf_local_copies(bool use_halo_stream)
        {
            using Lattice = core::lattice::D3Q19;
            domain::BlockDecompositionSpec spec;
            spec.blocks = {2, 2, 1};
            spec.halo_radius = 1;
            auto forest = domain::DomainDecomposer::generate_uniform(8, 6, 2, spec);
            std::vector<std::vector<Index>> ranks{{0, 1, 2, 3}};
            auto infos =
                communication::HaloTopologyBuilder::build(forest, ranks, LatticeTag::D3Q19);
            EXPECT_EQ(infos.size(), 4u);
            std::size_t local_halo_count = 0;
            for (const auto &info : infos)
                local_halo_count += info.local_halos.size();
            EXPECT_GT(local_halo_count, 0u);

            pipeline::LocalDomain local_domain;
            local_domain.blocks = infos;

            SimulationAssembly sim;
            sim.blocks.reserve(infos.size());
            for (std::size_t block_index = 0; block_index < infos.size(); ++block_index)
            {
                sim.blocks.emplace_back();
                auto &block = sim.blocks.back();
                block.nx = infos[block_index].block.nx();
                block.ny = infos[block_index].block.ny();
                block.nz = infos[block_index].block.nz();
                block.info = infos[block_index];
                block.distributed = true;
                auto &dist = block.add_fluid_distribution("f", LatticeTag::D3Q19,
                                                          /*has_force=*/false,
                                                          /*has_macro=*/true);
                auto &view = dist.pdf_view<Lattice>();
                const Index nodes = infos[block_index].block.total_nodes();
                for (Index n = 0; n < nodes; ++n)
                {
                    for (int q = 0; q < Lattice::Q; ++q)
                    {
                        view.write(n, q, 0) = real_t(1) + real_t(0.01) * static_cast<real_t>(q) +
                                              real_t(0.001) * static_cast<real_t>(n) +
                                              real_t(0.5) * static_cast<real_t>(block_index);
                    }
                }
                for (Index n = 0; n < nodes; ++n)
                {
                    dist.macro_view->rho(n) =
                        real_t(1) + real_t(0.001) * static_cast<real_t>(n + block_index);
                    dist.macro_view->ux(n) = real_t(0.01) * static_cast<real_t>(block_index + 1);
                    dist.macro_view->uy(n) = real_t(-0.02);
                    dist.macro_view->uz(n) = real_t(0.03);
                }
            }

            cuda_check(cudaSetDevice(0), "select device");
            std::vector<real_t *> device_pdf(infos.size(), nullptr);
            std::vector<real_t *> device_macro(infos.size(), nullptr);
            std::vector<std::size_t> pdf_bytes(infos.size(), 0);
            std::vector<std::size_t> macro_bytes(infos.size(), 0);
            for (std::size_t block_index = 0; block_index < infos.size(); ++block_index)
            {
                auto &dist = sim.blocks[block_index].distributions[0];
                const Index nodes = infos[block_index].block.total_nodes();
                pdf_bytes[block_index] =
                    static_cast<std::size_t>(nodes) *
                    static_cast<std::size_t>(dist.pdf_storage()->num_components()) * sizeof(real_t);
                macro_bytes[block_index] = static_cast<std::size_t>(nodes) * 4 * sizeof(real_t);
                cuda_check(cudaMalloc(&device_pdf[block_index], pdf_bytes[block_index]),
                           "allocate device pdf");
                cuda_check(cudaMalloc(&device_macro[block_index], macro_bytes[block_index]),
                           "allocate device macro");
                cuda_check(cudaMemcpy(device_pdf[block_index], dist.pdf_storage()->data(),
                                      pdf_bytes[block_index], cudaMemcpyHostToDevice),
                           "upload device pdf");
                cuda_check(cudaMemcpy(device_macro[block_index], dist.macro_storage->data(),
                                      macro_bytes[block_index], cudaMemcpyHostToDevice),
                           "upload device macro");
            }

            cudaStream_t compute_stream = nullptr;
            cuda_check(cudaStreamCreate(&compute_stream), "create compute stream");
            std::shared_ptr<communication::GpuHaloStream> halo_stream;
            if (use_halo_stream)
            {
                halo_stream = std::make_shared<communication::GpuHaloStream>();
                halo_stream->create(0);
            }

            std::vector<pipeline::pdf::GpuHaloBinding> bindings;
            bindings.reserve(infos.size());
            for (std::size_t block_index = 0; block_index < infos.size(); ++block_index)
            {
                auto &dist = sim.blocks[block_index].distributions[0];
                pipeline::pdf::GpuHaloBinding binding;
                binding.dist = &dist;
                binding.device_id = 0;
                binding.stream = compute_stream;
                binding.halo = halo_stream;
                binding.d_pdf = device_pdf[block_index];
                binding.d_macro = device_macro[block_index];
                binding.num_nodes = infos[block_index].block.total_nodes();
                binding.q = dist.q();
                bindings.push_back(binding);
            }
            auto strategy =
                std::make_unique<pipeline::pdf::GpuHaloPackStrategy>(std::move(bindings));
            auto transport = std::make_unique<DeviceLoopbackTransport>(false);
            {
                pipeline::pdf::MpiHaloExchange exchange;
                exchange.init(std::move(local_domain), sim, std::move(transport),
                              std::move(strategy));
                for (int step = 0; step < 4; ++step)
                {
                    exchange.begin(step & 1);
                    exchange.end();
                    cuda_check(cudaStreamSynchronize(compute_stream), "sync compute stream");
                }
            }

            PdfBuffers result;
            for (std::size_t block_index = 0; block_index < infos.size(); ++block_index)
            {
                std::vector<real_t> pdf(pdf_bytes[block_index] / sizeof(real_t));
                std::vector<real_t> macro(macro_bytes[block_index] / sizeof(real_t));
                cuda_check(cudaMemcpy(pdf.data(), device_pdf[block_index], pdf_bytes[block_index],
                                      cudaMemcpyDeviceToHost),
                           "download device pdf");
                cuda_check(cudaMemcpy(macro.data(), device_macro[block_index],
                                      macro_bytes[block_index], cudaMemcpyDeviceToHost),
                           "download device macro");
                result.pdf.insert(result.pdf.end(), pdf.begin(), pdf.end());
                result.macro.insert(result.macro.end(), macro.begin(), macro.end());
                cudaFree(device_pdf[block_index]);
                cudaFree(device_macro[block_index]);
            }
            cudaStreamDestroy(compute_stream);
            halo_stream.reset();
            return result;
        }

        TEST(GpuHaloExchange, PdfLocalCopiesWithIndependentStreamMatchLegacyPath)
        {
            if (!has_cuda_device())
                GTEST_SKIP() << "no CUDA device is available";

            const PdfBuffers streamed = run_pdf_local_copies(/*use_halo_stream=*/true);
            const PdfBuffers legacy = run_pdf_local_copies(/*use_halo_stream=*/false);
            ASSERT_EQ(streamed.pdf.size(), legacy.pdf.size());
            ASSERT_EQ(streamed.macro.size(), legacy.macro.size());
            EXPECT_EQ(std::memcmp(streamed.pdf.data(), legacy.pdf.data(),
                                  streamed.pdf.size() * sizeof(real_t)),
                      0);
            EXPECT_EQ(std::memcmp(streamed.macro.data(), legacy.macro.data(),
                                  streamed.macro.size() * sizeof(real_t)),
                      0);
        }

        template <class Lattice>
        std::unique_ptr<scheme::HOMEEngine<Lattice>> make_moment_engine(
            bool device_aware,
            pipeline::moment::MomentMpiHalo<Lattice, real_t, real_t, kernel_ns::NoSgs> **halo_out)
        {
            constexpr int dim = Lattice::D;
            const core::Index global_nx = 8;
            const core::Index global_ny = 4;
            const core::Index global_nz = dim == 3 ? 4 : 1;
            const std::array<bool, 3> periodic{false, true, dim == 3};

            GridSpec global;
            global.Nx = global_nx;
            global.Ny = global_ny;
            global.Nz = global_nz;
            global.per_x = periodic[0];
            global.per_y = periodic[1];
            global.per_z = periodic[2];

            domain::BlockDecompositionSpec spec;
            spec.blocks = {2, 1, 1};
            spec.halo_radius = 1;
            spec.per_x = periodic[0];
            spec.per_y = periodic[1];
            spec.per_z = periodic[2];
            auto forest =
                domain::DomainDecomposer::generate_uniform(global_nx, global_ny, global_nz, spec);
            std::vector<std::vector<Index>> ranks{{0}, {1}};
            LatticeTag tag = LatticeTag::D3Q19;
            if constexpr (dim == 2)
                tag = LatticeTag::D2Q9;
            auto all_infos = communication::HaloTopologyBuilder::build(forest, ranks, tag);
            EXPECT_EQ(all_infos.size(), 2u);
            auto info = all_infos[0];
            EXPECT_FALSE(info.communication_halos.empty());

            const auto &block_domain = info.block;
            const core::Index total = block_domain.total_nodes();
            const domain::GridGeometry local_geometry(block_domain.nx(), block_domain.ny(),
                                                      block_domain.nz());
            const domain::GridGeometry global_geometry(global_nx, global_ny, global_nz, periodic[0],
                                                       periodic[1], periodic[2]);
            const domain::BlockGeometry block_geometry(block_domain, global_geometry);

            std::vector<std::uint8_t> solid(static_cast<std::size_t>(total), 0);
            std::vector<std::uint8_t> owned(static_cast<std::size_t>(total), 0);
            for (core::Index n = 0; n < total; ++n)
            {
                const core::LatticeIndex memory_cell = local_geometry.coords(n);
                const core::LatticeIndex global_cell = block_geometry.to_global(memory_cell);
                if (!global_geometry.box().contains(global_cell))
                {
                    solid[static_cast<std::size_t>(n)] = 1;
                    continue;
                }
                const int lx = memory_cell.x;
                const int ly = memory_cell.y;
                const int lz = memory_cell.z;
                if (lx < static_cast<int>(block_domain.inner_x_begin()) ||
                    lx >= static_cast<int>(block_domain.inner_x_end()) ||
                    ly < static_cast<int>(block_domain.inner_y_begin()) ||
                    ly >= static_cast<int>(block_domain.inner_y_end()) ||
                    lz < static_cast<int>(block_domain.inner_z_begin()) ||
                    lz >= static_cast<int>(block_domain.inner_z_end()))
                    continue;
                if (!periodic[0] &&
                    (global_cell.x == 0 || global_cell.x == static_cast<int>(global_nx) - 1))
                    continue;
                if (!periodic[1] &&
                    (global_cell.y == 0 || global_cell.y == static_cast<int>(global_ny) - 1))
                    continue;
                if constexpr (dim >= 3)
                {
                    if (!periodic[2] &&
                        (global_cell.z == 0 || global_cell.z == static_cast<int>(global_nz) - 1))
                        continue;
                }
                owned[static_cast<std::size_t>(n)] = 1;
            }

            using block_t = pipeline::MomentBlock<Lattice, real_t, real_t, kernel_ns::NoSgs>;
            typename scheme::HOMEEngine<Lattice>::grid_t grid;
            grid.nx = static_cast<int>(block_domain.nx());
            grid.ny = static_cast<int>(block_domain.ny());
            grid.nz = static_cast<int>(block_domain.nz());
            grid.periodic = {block_domain.halo_x() > 0 ? false : periodic[0],
                             block_domain.halo_y() > 0 ? false : periodic[1],
                             dim == 3 ? (block_domain.halo_z() > 0 ? false : periodic[2]) : false};
            grid.transform = block_geometry.transform();
            auto block = std::make_unique<block_t>(block_domain, grid, std::move(solid),
                                                   std::vector<core::SurfaceData>{}, real_t(1.9));
            block->kernel->set_reconstruction_order(3);
            block->kernel->set_use_simd(true);
            block->kernel->set_owned_mask(std::move(owned));
            block->refresh_update_nodes();

            block_t *block_raw = block.get();
            std::vector<std::unique_ptr<block_t>> blocks;
            blocks.push_back(std::move(block));
            std::vector<block_t *> ptrs{block_raw};
            std::vector<communication::MpiBlockInfo> local_info{info};

            using halo_t =
                pipeline::moment::MomentMpiHalo<Lattice, real_t, real_t, kernel_ns::NoSgs>;
            auto halo = std::make_unique<halo_t>();
            halo->init(ptrs, local_info, std::make_unique<DeviceLoopbackTransport>(device_aware));
            *halo_out = halo.get();

            auto engine = std::make_unique<scheme::HOMEEngine<Lattice>>(
                global, std::move(blocks), std::move(halo), real_t(1.9));
            engine->initialize(
                [](int global_x, int global_y, int global_z, auto view, core::Index idx)
                {
                    const double x =
                        2.0 * 3.14159265358979323846 * (global_x + 0.5) / static_cast<double>(8);
                    const double y =
                        2.0 * 3.14159265358979323846 * (global_y + 0.5) / static_cast<double>(4);
                    view.set_rho(idx, 1.0);
                    view.set_u(idx, 0, 0.05 * std::sin(x) * std::cos(y));
                    view.set_u(idx, 1, -0.05 * std::cos(x) * std::sin(y));
                    if constexpr (dim == 3)
                        view.set_u(idx, 2, 0.02 * std::sin(global_z + 0.5));
                    for (int c = 0; c < representation::moment::MomentLayout<dim>::n_pi; ++c)
                        view.set_pi(idx, c, 0.0);
                });
            return engine;
        }

        template <class Lattice>
        void compare_moment_states(scheme::HOMEEngine<Lattice> &lhs,
                                   scheme::HOMEEngine<Lattice> &rhs)
        {
            lhs.sync_to_host();
            rhs.sync_to_host();
            EXPECT_EQ(lhs.num_local_blocks(), rhs.num_local_blocks());
            const std::size_t block_count =
                std::min(lhs.num_local_blocks(), rhs.num_local_blocks());
            for (std::size_t block_index = 0; block_index < block_count; ++block_index)
            {
                auto left = lhs.block(static_cast<int>(block_index)).current_view();
                auto right = rhs.block(static_cast<int>(block_index)).current_view();
                const Index nodes = left.num_nodes();
                for (Index n = 0; n < nodes; ++n)
                {
                    EXPECT_EQ(left.rho(n), right.rho(n));
                    for (int d = 0; d < Lattice::D; ++d)
                        EXPECT_EQ(left.u(n, d), right.u(n, d));
                    for (int c = 0; c < representation::moment::MomentLayout<Lattice::D>::n_pi; ++c)
                        EXPECT_EQ(left.pi(n, c), right.pi(n, c));
                }
            }
        }

        template <class Lattice>
        void run_moment_steps(
            scheme::HOMEEngine<Lattice> &engine,
            pipeline::moment::MomentMpiHalo<Lattice, real_t, real_t, kernel_ns::NoSgs> *halo,
            bool expect_device, int steps)
        {
            for (int step = 0; step < steps; ++step)
            {
                engine.begin_step();
                engine.collide_emit_pass();
                engine.exchange_begin();
                EXPECT_EQ(halo->uses_device_transfer(), expect_device);
                engine.exchange_end();
                engine.stream_commit_pass();
                engine.commit_force();
                engine.swap_stage();
            }
        }

        TEST(GpuHaloExchange, MomentDeviceTransferMatchesHostStagingBitwise)
        {
            if (!has_cuda_device())
                GTEST_SKIP() << "no CUDA device is available";

            using Lattice = core::lattice::D3Q19;
            pipeline::moment::MomentMpiHalo<Lattice, real_t, real_t, kernel_ns::NoSgs> *host_halo =
                nullptr;
            pipeline::moment::MomentMpiHalo<Lattice, real_t, real_t, kernel_ns::NoSgs>
                *device_halo = nullptr;
            auto host_engine = make_moment_engine<Lattice>(/*device_aware=*/false, &host_halo);
            auto device_engine = make_moment_engine<Lattice>(/*device_aware=*/true, &device_halo);

            std::string error;
            if (!host_engine->enable_gpu(error))
                GTEST_SKIP() << error;
            if (!device_engine->enable_gpu(error))
                GTEST_SKIP() << error;

            run_moment_steps(*host_engine, host_halo, /*expect_device=*/false, 3);
            run_moment_steps(*device_engine, device_halo, /*expect_device=*/true, 3);
            EXPECT_TRUE(device_halo->uses_device_transfer());
            compare_moment_states(*host_engine, *device_engine);
        }

        template <class Lattice>
        std::unique_ptr<scheme::HOMEEngine<Lattice>> make_moment_engine_multi(
            bool device_aware,
            pipeline::moment::MomentMpiHalo<Lattice, real_t, real_t, kernel_ns::NoSgs> **halo_out)
        {
            constexpr int dim = Lattice::D;
            const core::Index global_nx = 8;
            const core::Index global_ny = 8;
            const core::Index global_nz = dim == 3 ? 4 : 1;
            const std::array<bool, 3> periodic{false, true, dim == 3};

            GridSpec global;
            global.Nx = global_nx;
            global.Ny = global_ny;
            global.Nz = global_nz;
            global.per_x = periodic[0];
            global.per_y = periodic[1];
            global.per_z = periodic[2];

            domain::BlockDecompositionSpec spec;
            spec.blocks = {2, 2, 1};
            spec.halo_radius = 1;
            spec.per_x = periodic[0];
            spec.per_y = periodic[1];
            spec.per_z = periodic[2];
            auto forest =
                domain::DomainDecomposer::generate_uniform(global_nx, global_ny, global_nz, spec);
            std::vector<std::vector<Index>> ranks{{0, 2}, {1, 3}};
            LatticeTag tag = LatticeTag::D3Q19;
            if constexpr (dim == 2)
                tag = LatticeTag::D2Q9;
            auto all_infos = communication::HaloTopologyBuilder::build(forest, ranks, tag);
            std::vector<communication::MpiBlockInfo> local_infos;
            for (const Index block_id : ranks[0])
            {
                for (const auto &info : all_infos)
                {
                    if (info.block.block_id() == block_id)
                        local_infos.push_back(info);
                }
            }
            EXPECT_EQ(local_infos.size(), 2u);
            std::size_t local_halo_count = 0;
            std::size_t cross_rank_count = 0;
            for (const auto &info : local_infos)
            {
                local_halo_count += info.local_halos.size();
                for (const auto &entry : info.communication_halos)
                {
                    if (entry.second.neighbor_rank >= 0)
                        ++cross_rank_count;
                }
            }
            EXPECT_GT(local_halo_count, 0u);
            EXPECT_GT(cross_rank_count, 0u);

            using block_t = pipeline::MomentBlock<Lattice, real_t, real_t, kernel_ns::NoSgs>;
            const domain::GridGeometry global_geometry(global_nx, global_ny, global_nz, periodic[0],
                                                       periodic[1], periodic[2]);
            std::vector<std::unique_ptr<block_t>> blocks;
            std::vector<block_t *> ptrs;
            for (const auto &info : local_infos)
            {
                const auto &block_domain = info.block;
                const core::Index total = block_domain.total_nodes();
                const domain::GridGeometry local_geometry(block_domain.nx(), block_domain.ny(),
                                                          block_domain.nz());
                const domain::BlockGeometry block_geometry(block_domain, global_geometry);
                std::vector<std::uint8_t> solid(static_cast<std::size_t>(total), 0);
                std::vector<std::uint8_t> owned(static_cast<std::size_t>(total), 0);
                for (core::Index n = 0; n < total; ++n)
                {
                    const core::LatticeIndex memory_cell = local_geometry.coords(n);
                    const core::LatticeIndex global_cell = block_geometry.to_global(memory_cell);
                    if (!global_geometry.box().contains(global_cell))
                    {
                        solid[static_cast<std::size_t>(n)] = 1;
                        continue;
                    }
                    const int lx = memory_cell.x;
                    const int ly = memory_cell.y;
                    const int lz = memory_cell.z;
                    if (lx < static_cast<int>(block_domain.inner_x_begin()) ||
                        lx >= static_cast<int>(block_domain.inner_x_end()) ||
                        ly < static_cast<int>(block_domain.inner_y_begin()) ||
                        ly >= static_cast<int>(block_domain.inner_y_end()) ||
                        lz < static_cast<int>(block_domain.inner_z_begin()) ||
                        lz >= static_cast<int>(block_domain.inner_z_end()))
                        continue;
                    if (!periodic[0] &&
                        (global_cell.x == 0 || global_cell.x == static_cast<int>(global_nx) - 1))
                        continue;
                    if (!periodic[1] &&
                        (global_cell.y == 0 || global_cell.y == static_cast<int>(global_ny) - 1))
                        continue;
                    if constexpr (dim >= 3)
                    {
                        if (!periodic[2] && (global_cell.z == 0 ||
                                             global_cell.z == static_cast<int>(global_nz) - 1))
                            continue;
                    }
                    owned[static_cast<std::size_t>(n)] = 1;
                }

                typename scheme::HOMEEngine<Lattice>::grid_t grid;
                grid.nx = static_cast<int>(block_domain.nx());
                grid.ny = static_cast<int>(block_domain.ny());
                grid.nz = static_cast<int>(block_domain.nz());
                grid.periodic = {block_domain.halo_x() > 0 ? false : periodic[0],
                                 block_domain.halo_y() > 0 ? false : periodic[1],
                                 dim == 3 ? (block_domain.halo_z() > 0 ? false : periodic[2])
                                          : false};
                grid.transform = block_geometry.transform();
                auto block =
                    std::make_unique<block_t>(block_domain, grid, std::move(solid),
                                              std::vector<core::SurfaceData>{}, real_t(1.9));
                block->kernel->set_reconstruction_order(3);
                block->kernel->set_use_simd(true);
                block->kernel->set_owned_mask(std::move(owned));
                block->refresh_update_nodes();
                ptrs.push_back(block.get());
                blocks.push_back(std::move(block));
            }

            using halo_t =
                pipeline::moment::MomentMpiHalo<Lattice, real_t, real_t, kernel_ns::NoSgs>;
            auto halo = std::make_unique<halo_t>();
            halo->init(ptrs, local_infos, std::make_unique<DeviceLoopbackTransport>(device_aware));
            EXPECT_GT(halo->message_count(), 1u);
            EXPECT_GT(halo->local_copy_count(), 0u);
            *halo_out = halo.get();

            auto engine = std::make_unique<scheme::HOMEEngine<Lattice>>(
                global, std::move(blocks), std::move(halo), real_t(1.9));
            engine->initialize(
                [](int global_x, int global_y, int global_z, auto view, core::Index idx)
                {
                    const double x =
                        2.0 * 3.14159265358979323846 * (global_x + 0.5) / static_cast<double>(8);
                    const double y =
                        2.0 * 3.14159265358979323846 * (global_y + 0.5) / static_cast<double>(8);
                    view.set_rho(idx, 1.0);
                    view.set_u(idx, 0, 0.05 * std::sin(x) * std::cos(y));
                    view.set_u(idx, 1, -0.05 * std::cos(x) * std::sin(y));
                    if constexpr (dim == 3)
                        view.set_u(idx, 2, 0.02 * std::sin(global_z + 0.5));
                    for (int c = 0; c < representation::moment::MomentLayout<dim>::n_pi; ++c)
                        view.set_pi(idx, c, 0.0);
                });
            return engine;
        }

        TEST(GpuHaloExchange, MomentMultiBlockDeviceTransferMatchesHostStagingBitwise)
        {
            if (!has_cuda_device())
                GTEST_SKIP() << "no CUDA device is available";

            using Lattice = core::lattice::D3Q19;
            pipeline::moment::MomentMpiHalo<Lattice, real_t, real_t, kernel_ns::NoSgs> *host_halo =
                nullptr;
            pipeline::moment::MomentMpiHalo<Lattice, real_t, real_t, kernel_ns::NoSgs>
                *device_halo = nullptr;
            auto host_engine =
                make_moment_engine_multi<Lattice>(/*device_aware=*/false, &host_halo);
            auto device_engine =
                make_moment_engine_multi<Lattice>(/*device_aware=*/true, &device_halo);

            std::string error;
            if (!host_engine->enable_gpu(error))
                GTEST_SKIP() << error;
            if (!device_engine->enable_gpu(error))
                GTEST_SKIP() << error;

            run_moment_steps(*host_engine, host_halo, /*expect_device=*/false, 3);
            run_moment_steps(*device_engine, device_halo, /*expect_device=*/true, 3);
            EXPECT_TRUE(device_halo->uses_device_transfer());
            compare_moment_states(*host_engine, *device_engine);
        }

        const char *kSmallForceFieldYaml = R"YAML(
Materials:
  dense: { density: 1.8 }
  light: { density: 0.2 }

Domain:
  Resolution: 2

Physics:
  Model: "Pseudopotential"
  L0: 1.0
  Re: 75.0
  G: -5.0
  gravity: -2e-4

Execution:
  MaxSteps: 2
  Backend: "Cuda"
  Convergence:
    Enabled: false
  Observers:
    - type: "FieldSnapshot"
      interval: 1000000

Zones:
  - name: "ambient_fluid"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [1.0, 1.0, 1.0] }
    material: "dense"
  - name: "bubble"
    geometry:
      type: "Sphere"
      center: [0.5, 0.5, 0.5]
      radius: 0.2
    material: "light"
  - name: "walls"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [0.1, 1.0, 1.0] }
    boundary: "BounceBack"
)YAML";

        TEST(GpuCollisionReset, ClearsDeviceForceWhenInnerListIsEmpty)
        {
            if (!has_cuda_device())
                GTEST_SKIP() << "no CUDA device is available";

            const auto root = std::filesystem::temp_directory_path() / "opencal_t12_gpu_reset";
            std::filesystem::create_directories(root);
            const auto config_path = root / "case.yaml";
            {
                std::ofstream(config_path, std::ios::binary | std::ios::trunc)
                    << kSmallForceFieldYaml;
            }

            paramweave::Parameter params;
            params.load(config_path.string());
            auto sim = Simulation::init(params.view(), "gpu_reset", (root / "out").string());

            auto &block = sim.assembly().blocks.front();
            ASSERT_NE(block.index_lists, nullptr);
            ASSERT_TRUE(block.index_lists->inner_nodes().empty());
            ASSERT_FALSE(block.index_lists->outer_nodes().empty());

            auto &device_assembly = sim.assembly().device_assemblies.front();
            ASSERT_EQ(device_assembly.num_distributions(), 1u);
            auto &force_storage = device_assembly[0].force_storage;
            ASSERT_TRUE(force_storage.has_value());
            ASSERT_TRUE(force_storage->valid());
            auto &error_mask = device_assembly[0].error_mask;
            ASSERT_TRUE(error_mask != nullptr);

            const Index nodes = block.num_nodes();
            std::vector<real_t> sentinel(static_cast<std::size_t>(nodes) * 3, real_t(123.5));
            const std::size_t force_bytes = sentinel.size() * sizeof(real_t);
            cuda_check(cudaMemcpy(force_storage->data(), sentinel.data(), force_bytes,
                                  cudaMemcpyHostToDevice),
                       "seed device force");
            const std::uint64_t error_sentinel = 0xFFFFULL;
            cuda_check(cudaMemcpy(error_mask.get(), &error_sentinel, sizeof(error_sentinel),
                                  cudaMemcpyHostToDevice),
                       "seed device error mask");

            ASSERT_EQ(sim.run_to(1), RunStatus::Completed);

            std::vector<real_t> after_reset(sentinel.size(), real_t(-1));
            cuda_check(cudaMemcpy(after_reset.data(), force_storage->data(), force_bytes,
                                  cudaMemcpyDeviceToHost),
                       "read device force");
            for (const real_t value : after_reset)
            {
                EXPECT_NE(value, real_t(123.5));
                EXPECT_TRUE(std::isfinite(value));
            }
            std::uint64_t error_after = 0;
            cuda_check(cudaMemcpy(&error_after, error_mask.get(), sizeof(error_after),
                                  cudaMemcpyDeviceToHost),
                       "read device error mask");
            EXPECT_EQ(error_after, std::uint64_t(0));

            sim.finalize();
        }
    } // namespace
} // namespace opencal

#else

TEST(GpuHaloExchange, RequiresCudaBuild)
{
    GTEST_SKIP() << "CUDA backend is not compiled in";
}

#endif // OPENCAL_ENABLE_CUDA
