// ============================================================================
//  gpu_halo_codec.cpp — halo codec bound to a distribution's device state
// ============================================================================
//
//  交换的每一跳都是：设备打包 → 传输 → 设备解包。宿主缓冲只是传输载体，不是
//  状态来源：GPU 后端里分布函数每步都在设备上推进，宿主副本要等观测才更新。
//  设备指针直传可用时，打包与解包都直接落在通信缓冲的设备内存里，跳过宿主
//  中转；否则把同一份载荷在宿主与设备之间搬运，布局与校验完全不变。
//
//  打包/解包内核跑在独立 halo 流上，通过事件与计算流建立两条依赖边：打包前
//  等待计算流写完当前层，解包后让计算流等待 ghost 写入完成。
//
//  内核启动在 gpu_halo.cu，这里只做缓冲管理与搬运顺序。

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/pipeline/pdf/gpu_halo_codec.hpp>

#include <OpenCAL/communication/halo_pack.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/io/logger.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace opencal::pipeline::pdf
{

    namespace
    {

        void check_cuda(cudaError_t status, const char *what)
        {
            if (status != cudaSuccess)
                throw DeviceError(std::string("gpu halo: ") + what + ": " +
                                  cudaGetErrorString(status));
        }

        /// 打包/解包一次的面节点数决定了临时缓冲大小；缓冲随最大的面增长后复用，
        /// 避免每步每个方向都重新 cudaMalloc。
        class GpuHaloCodec final : public communication::IHaloCodec
        {
          public:
            explicit GpuHaloCodec(GpuHaloBinding binding) : b_(binding)
            {
            }

            ~GpuHaloCodec() override
            {
                if (!owns_buffers_)
                    return;
                cudaSetDevice(b_.device_id);
                if (d_nodes_)
                    cudaFree(d_nodes_);
                if (d_send_)
                    cudaFree(d_send_);
                if (d_recv_)
                    cudaFree(d_recv_);
            }

            core::Index payload_size() const override
            {
                return static_cast<core::Index>(b_.q);
            }

            void pack(core::span<const core::Index> nodes, core::real_t *out,
                      int parity) const override
            {
                const core::Index n = static_cast<core::Index>(nodes.size());
                if (n == 0)
                    return;
                const std::size_t elems =
                    static_cast<std::size_t>(n) * static_cast<std::size_t>(b_.q);
                reserve(n, elems);

                cudaSetDevice(b_.device_id);
                cudaStream_t stream = halo_stream();
                wait_compute_before_pack();
                cudaMemcpyAsync(d_nodes_, nodes.data(),
                                static_cast<std::size_t>(n) * sizeof(core::Index),
                                cudaMemcpyHostToDevice, stream);
                communication::launch_halo_pack(b_.dist->lattice_tag, d_nodes_, n, b_.current_pdf(),
                                                d_send_, b_.num_nodes, b_.q, parity, stream);
                // 打包结果就是 MPI 的发送缓冲，传输之前必须落到宿主内存。
                cudaMemcpyAsync(out, d_send_, elems * sizeof(core::real_t), cudaMemcpyDeviceToHost,
                                stream);
                synchronize_halo();
            }

            void unpack(core::span<const core::Index> nodes, const core::real_t *in,
                        int parity) override
            {
                const core::Index n = static_cast<core::Index>(nodes.size());
                if (n == 0)
                    return;
                const std::size_t elems =
                    static_cast<std::size_t>(n) * static_cast<std::size_t>(b_.q);
                reserve(n, elems);

                cudaSetDevice(b_.device_id);
                cudaStream_t stream = halo_stream();
                cudaMemcpyAsync(d_nodes_, nodes.data(),
                                static_cast<std::size_t>(n) * sizeof(core::Index),
                                cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_recv_, in, elems * sizeof(core::real_t), cudaMemcpyHostToDevice,
                                stream);
                communication::launch_halo_unpack(b_.dist->lattice_tag, d_nodes_, n, d_recv_,
                                                  b_.current_pdf(), b_.d_macro, b_.num_nodes, b_.q,
                                                  parity, stream);
                // 下一个阶段的碰撞要读这些 ghost 节点；没有独立流时保持同步等待，
                // 有独立流时只让计算流等待事件，宿主可以继续排队后续阶段。
                if (has_dedicated_stream())
                {
                    finish_halo_before_compute();
                }
                else
                {
                    cudaStreamSynchronize(stream);
                }
            }

            bool supports_device_buffers() const override
            {
                return true;
            }

            void *allocate_device_buffer(std::size_t bytes) const override
            {
                if (bytes == 0)
                    return nullptr;
                cudaSetDevice(b_.device_id);
                void *buffer = nullptr;
                cudaError_t status = cudaMalloc(&buffer, bytes);
                if (status != cudaSuccess)
                    throw std::runtime_error(std::string("gpu halo: cudaMalloc failed: ") +
                                             cudaGetErrorString(status));
                return buffer;
            }

            void free_device_buffer(void *buffer) const override
            {
                if (buffer == nullptr)
                    return;
                check_cuda(cudaSetDevice(b_.device_id), "cudaSetDevice");
                check_cuda(cudaFree(buffer), "cudaFree device buffer");
            }

            void upload_device_bytes(void *device_destination, const void *host_source,
                                     std::size_t bytes) const override
            {
                if (bytes == 0)
                    return;
                check_cuda(cudaSetDevice(b_.device_id), "cudaSetDevice");
                check_cuda(cudaMemcpyAsync(device_destination, host_source, bytes,
                                           cudaMemcpyHostToDevice, halo_stream()),
                           "upload device bytes");
            }

            void download_device_bytes(void *host_destination, const void *device_source,
                                       std::size_t bytes) const override
            {
                if (bytes == 0)
                    return;
                check_cuda(cudaSetDevice(b_.device_id), "cudaSetDevice");
                check_cuda(cudaMemcpyAsync(host_destination, device_source, bytes,
                                           cudaMemcpyDeviceToHost, halo_stream()),
                           "download device bytes");
            }

            void synchronize_device() const override
            {
                check_cuda(cudaSetDevice(b_.device_id), "cudaSetDevice");
                synchronize_halo();
            }

            void pack_device(core::span<const core::Index> nodes, core::real_t *device_out,
                             int parity) const override
            {
                const core::Index n = static_cast<core::Index>(nodes.size());
                if (n == 0)
                    return;
                reserve_nodes(n);

                check_cuda(cudaSetDevice(b_.device_id), "cudaSetDevice");
                cudaStream_t stream = halo_stream();
                wait_compute_before_pack();
                check_cuda(cudaMemcpyAsync(d_nodes_, nodes.data(),
                                           static_cast<std::size_t>(n) * sizeof(core::Index),
                                           cudaMemcpyHostToDevice, stream),
                           "upload halo node list");
                communication::launch_halo_pack(b_.dist->lattice_tag, d_nodes_, n, b_.current_pdf(),
                                                device_out, b_.num_nodes, b_.q, parity, stream);
            }

            void unpack_device(core::span<const core::Index> nodes, const core::real_t *device_in,
                               int parity) override
            {
                const core::Index n = static_cast<core::Index>(nodes.size());
                if (n == 0)
                    return;
                reserve_nodes(n);

                check_cuda(cudaSetDevice(b_.device_id), "cudaSetDevice");
                cudaStream_t stream = halo_stream();
                check_cuda(cudaMemcpyAsync(d_nodes_, nodes.data(),
                                           static_cast<std::size_t>(n) * sizeof(core::Index),
                                           cudaMemcpyHostToDevice, stream),
                           "upload halo node list");
                communication::launch_halo_unpack(b_.dist->lattice_tag, d_nodes_, n, device_in,
                                                  b_.current_pdf(), b_.d_macro, b_.num_nodes, b_.q,
                                                  parity, stream);
                if (has_dedicated_stream())
                {
                    finish_halo_before_compute();
                }
                else
                {
                    cudaStreamSynchronize(stream);
                }
            }

          private:
            bool has_dedicated_stream() const
            {
                return b_.halo && b_.halo->valid();
            }

            cudaStream_t halo_stream() const
            {
                return has_dedicated_stream() ? b_.halo->stream() : b_.stream;
            }

            /// 打包读取的是计算流产出的状态，先记录计算流当前位置再让 halo 流等待。
            void wait_compute_before_pack() const
            {
                if (!has_dedicated_stream())
                    return;
                b_.halo->record_compute_done(b_.stream);
                b_.halo->halo_wait_compute();
            }

            /// 解包写完了 ghost，计算流后续的边界与外侧碰撞必须等它。
            void finish_halo_before_compute() const
            {
                b_.halo->record_halo_done();
                b_.halo->compute_wait_halo(b_.stream);
            }

            void synchronize_halo() const
            {
                if (has_dedicated_stream())
                    b_.halo->synchronize();
                else
                    cudaStreamSynchronize(b_.stream);
            }

            void reserve_nodes(core::Index n) const
            {
                owns_buffers_ = true;
                cudaSetDevice(b_.device_id);
                if (n > nodes_cap_)
                {
                    if (d_nodes_)
                        cudaFree(d_nodes_);
                    d_nodes_ = nullptr;
                    cudaMalloc(&d_nodes_, static_cast<std::size_t>(n) * sizeof(core::Index));
                    nodes_cap_ = n;
                }
            }

            void reserve(core::Index n, std::size_t elems) const
            {
                reserve_nodes(n);
                if (elems > send_cap_)
                {
                    if (d_send_)
                        cudaFree(d_send_);
                    d_send_ = nullptr;
                    cudaMalloc(&d_send_, elems * sizeof(core::real_t));
                    send_cap_ = elems;
                }
                if (elems > recv_cap_)
                {
                    if (d_recv_)
                        cudaFree(d_recv_);
                    d_recv_ = nullptr;
                    cudaMalloc(&d_recv_, elems * sizeof(core::real_t));
                    recv_cap_ = elems;
                }
            }

            GpuHaloBinding b_;
            mutable core::Index *d_nodes_ = nullptr;
            mutable core::real_t *d_send_ = nullptr;
            mutable core::real_t *d_recv_ = nullptr;
            mutable core::Index nodes_cap_ = 0;
            mutable std::size_t send_cap_ = 0;
            mutable std::size_t recv_cap_ = 0;
            mutable bool owns_buffers_ = false;
        };

    } // namespace

    // ============================================================================
    //  GpuHaloPackStrategy
    // ============================================================================

    GpuHaloPackStrategy::GpuHaloPackStrategy(std::vector<GpuHaloBinding> bindings)
        : bindings_(std::move(bindings))
    {
    }

    std::unique_ptr<communication::IHaloCodec> GpuHaloPackStrategy::make_codec(
        SimulationAssembly::Distribution &dist) const
    {
        for (const auto &b : bindings_)
        {
            if (b.dist != &dist)
                continue;
            // 没有设备副本的分布仍由宿主推进，宿主就是它的权威状态，用宿主 codec
            // 交换才与它的推进位置一致。
            if (b.d_pdf == nullptr && !b.pdf_mirror)
                break;
            if (!communication::has_halo_kernel(dist.lattice_tag))
            {
                throw std::invalid_argument("halo exchange has no device kernel for " +
                                            std::string(lattice_name(dist.lattice_tag)) +
                                            "; run this case with CpuSerial or CpuOmp");
            }
            return std::make_unique<GpuHaloCodec>(b);
        }
        return FullPdfPack{}.make_codec(dist);
    }

} // namespace opencal::pipeline::pdf

#endif // OPENCAL_ENABLE_CUDA
