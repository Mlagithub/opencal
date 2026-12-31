// ============================================================================
//  gpu_halo_codec.cpp — halo codec bound to a distribution's device state
// ============================================================================
//
//  Every exchange hop runs device pack -> transport -> device unpack.  Host
//  buffers are only transport staging when GPU-aware MPI is disabled.  Face
//  node index lists are uploaded once and cached on device because halo
//  topology stays fixed between regrids.  Same-rank neighbour patches copy
//  directly through a device scratch buffer without touching host memory.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/pipeline/pdf/gpu_halo_codec.hpp>

#include <OpenCAL/communication/halo_pack.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/io/logger.hpp>

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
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

        struct NodeListKey
        {
            const core::Index *data = nullptr;
            std::size_t size = 0;

            bool operator==(const NodeListKey &other) const noexcept
            {
                return data == other.data && size == other.size;
            }
        };

        struct NodeListKeyHash
        {
            std::size_t operator()(const NodeListKey &key) const noexcept
            {
                std::size_t h = std::hash<const void *>{}(key.data);
                h ^= std::hash<std::size_t>{}(key.size) + 0x9e3779b97f4a7c15ULL + (h << 6) +
                     (h >> 2);
                return h;
            }
        };

        /// Device halo codec with cached face index lists and reusable scratch
        /// buffers so steady-state steps avoid repeated allocations and static
        /// index H2D uploads.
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
                for (auto &entry : node_cache_)
                {
                    if (entry.second)
                        cudaFree(entry.second);
                }
                node_cache_.clear();
                if (d_send_)
                    cudaFree(d_send_);
                if (d_recv_)
                    cudaFree(d_recv_);
                if (h_send_pinned_)
                    cudaFreeHost(h_send_pinned_);
                if (h_recv_pinned_)
                    cudaFreeHost(h_recv_pinned_);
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
                reserve_values(elems);

                cudaSetDevice(b_.device_id);
                cudaStream_t stream = halo_stream();
                const core::Index *d_nodes = cached_device_nodes(nodes, stream);
                wait_compute_before_pack();
                communication::launch_halo_pack(b_.dist->lattice_tag, d_nodes, n, b_.current_pdf(),
                                                d_send_, b_.num_nodes, b_.q, parity, stream);
                // Stage D2H through pinned host memory to avoid implicit driver
                // pageable-buffer staging syncs; synchronize_halo() completes
                // before copying into the caller's MPI buffer.
                const std::size_t bytes = elems * sizeof(core::real_t);
                cudaMemcpyAsync(h_send_pinned_, d_send_, bytes, cudaMemcpyDeviceToHost, stream);
                synchronize_halo();
                std::memcpy(out, h_send_pinned_, bytes);
            }

            void unpack(core::span<const core::Index> nodes, const core::real_t *in,
                        int parity) override
            {
                const core::Index n = static_cast<core::Index>(nodes.size());
                if (n == 0)
                    return;
                const std::size_t elems =
                    static_cast<std::size_t>(n) * static_cast<std::size_t>(b_.q);
                reserve_values(elems);

                cudaSetDevice(b_.device_id);
                cudaStream_t stream = halo_stream();
                const core::Index *d_nodes = cached_device_nodes(nodes, stream);
                // Stage H2D through pinned host memory to avoid implicit driver
                // pageable-buffer staging syncs.  Sync only if a prior unpack
                // DMA is still reading h_recv_pinned_.
                const std::size_t bytes = elems * sizeof(core::real_t);
                if (recv_pinned_busy_)
                    synchronize_halo();
                std::memcpy(h_recv_pinned_, in, bytes);
                cudaMemcpyAsync(d_recv_, h_recv_pinned_, bytes, cudaMemcpyHostToDevice, stream);
                recv_pinned_busy_ = true;
                communication::launch_halo_unpack(b_.dist->lattice_tag, d_nodes, n, d_recv_,
                                                  b_.current_pdf(), b_.d_macro, b_.num_nodes, b_.q,
                                                  parity, stream);
                if (has_dedicated_stream())
                    finish_halo_before_compute();
                else
                    cudaStreamSynchronize(stream);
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

                check_cuda(cudaSetDevice(b_.device_id), "cudaSetDevice");
                cudaStream_t stream = halo_stream();
                const core::Index *d_nodes = cached_device_nodes(nodes, stream);
                wait_compute_before_pack();
                communication::launch_halo_pack(b_.dist->lattice_tag, d_nodes, n, b_.current_pdf(),
                                                device_out, b_.num_nodes, b_.q, parity, stream);
            }

            void unpack_device(core::span<const core::Index> nodes, const core::real_t *device_in,
                               int parity) override
            {
                const core::Index n = static_cast<core::Index>(nodes.size());
                if (n == 0)
                    return;

                check_cuda(cudaSetDevice(b_.device_id), "cudaSetDevice");
                cudaStream_t stream = halo_stream();
                const core::Index *d_nodes = cached_device_nodes(nodes, stream);
                communication::launch_halo_unpack(b_.dist->lattice_tag, d_nodes, n, device_in,
                                                  b_.current_pdf(), b_.d_macro, b_.num_nodes, b_.q,
                                                  parity, stream);
                if (has_dedicated_stream())
                    finish_halo_before_compute();
                else
                    cudaStreamSynchronize(stream);
            }

            bool copy_to_peer_device(core::span<const core::Index> source_nodes,
                                     core::span<const core::Index> destination_nodes,
                                     communication::IHaloCodec &destination_codec,
                                     int parity) const override
            {
                auto *peer = dynamic_cast<GpuHaloCodec *>(&destination_codec);
                if (peer == nullptr || peer->b_.device_id != b_.device_id)
                    return false;
                const core::Index n = static_cast<core::Index>(source_nodes.size());
                if (n == 0)
                    return true;
                const std::size_t elems =
                    static_cast<std::size_t>(n) * static_cast<std::size_t>(b_.q);
                reserve_values(elems);
                pack_device(source_nodes, d_send_, parity);
                peer->unpack_device(destination_nodes, d_send_, parity);
                return true;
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

            void wait_compute_before_pack() const
            {
                if (!has_dedicated_stream())
                    return;
                b_.halo->record_compute_done(b_.stream);
                b_.halo->halo_wait_compute();
            }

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
                recv_pinned_busy_ = false;
            }

            // Face index vectors owned by BlockHaloEngine keep stable addresses
            // and sizes between regrids, so caching avoids per-step pageable H2D.
            const core::Index *cached_device_nodes(core::span<const core::Index> nodes,
                                                   cudaStream_t stream) const
            {
                const NodeListKey key{nodes.data(), nodes.size()};
                auto it = node_cache_.find(key);
                if (it != node_cache_.end())
                    return it->second;

                owns_buffers_ = true;
                core::Index *d_ptr = nullptr;
                const std::size_t bytes = nodes.size() * sizeof(core::Index);
                check_cuda(cudaMalloc(&d_ptr, bytes), "allocate cached halo node list");
                check_cuda(cudaMemcpyAsync(d_ptr, nodes.data(), bytes, cudaMemcpyHostToDevice,
                                           stream),
                           "upload cached halo node list");
                node_cache_.emplace(key, d_ptr);
                return d_ptr;
            }

            void reserve_values(std::size_t elems) const
            {
                owns_buffers_ = true;
                cudaSetDevice(b_.device_id);
                if (elems > send_cap_)
                {
                    if (d_send_)
                        cudaFree(d_send_);
                    d_send_ = nullptr;
                    check_cuda(cudaMalloc(&d_send_, elems * sizeof(core::real_t)),
                               "allocate halo send buffer");
                    send_cap_ = elems;
                }
                if (elems > recv_cap_)
                {
                    if (d_recv_)
                        cudaFree(d_recv_);
                    d_recv_ = nullptr;
                    check_cuda(cudaMalloc(&d_recv_, elems * sizeof(core::real_t)),
                               "allocate halo recv buffer");
                    recv_cap_ = elems;
                }
                if (elems > pinned_cap_)
                {
                    if (recv_pinned_busy_)
                        synchronize_halo();
                    if (h_send_pinned_)
                        cudaFreeHost(h_send_pinned_);
                    if (h_recv_pinned_)
                        cudaFreeHost(h_recv_pinned_);
                    h_send_pinned_ = nullptr;
                    h_recv_pinned_ = nullptr;
                    check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&h_send_pinned_),
                                             elems * sizeof(core::real_t), cudaHostAllocDefault),
                               "allocate pinned halo send staging buffer");
                    check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&h_recv_pinned_),
                                             elems * sizeof(core::real_t), cudaHostAllocDefault),
                               "allocate pinned halo recv staging buffer");
                    pinned_cap_ = elems;
                }
            }

            GpuHaloBinding b_;
            mutable std::unordered_map<NodeListKey, core::Index *, NodeListKeyHash> node_cache_;
            mutable core::real_t *d_send_ = nullptr;
            mutable core::real_t *d_recv_ = nullptr;
            mutable core::real_t *h_send_pinned_ = nullptr;
            mutable core::real_t *h_recv_pinned_ = nullptr;
            mutable std::size_t send_cap_ = 0;
            mutable std::size_t recv_cap_ = 0;
            mutable std::size_t pinned_cap_ = 0;
            mutable bool recv_pinned_busy_ = false;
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
            if (b.d_pdf == nullptr)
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
