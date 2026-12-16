// ============================================================================
//  gpu_halo_codec.cpp — halo codec bound to a distribution's device state
// ============================================================================
//
//  交换的每一跳都是：设备打包 → D2H 到宿主 → MPI → H2D → 设备解包。宿主缓冲
//  只是传输载体，不再是状态来源：GPU 后端里分布函数每步都在设备上推进，宿主
//  副本要等观测才更新。
//
//  内核启动在 gpu_halo.cu，这里只做缓冲管理与搬运顺序。

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/communication/gpu_halo_codec.hpp>
#include <OpenCAL/communication/halo_pack.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/io/logger.hpp>

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace opencal::communication {

namespace {

/// 打包/解包一次的面节点数决定了临时缓冲大小；缓冲随最大的面增长后复用，
/// 避免每步每个方向都重新 cudaMalloc。
class GpuHaloCodec final : public IHaloCodec {
public:
    explicit GpuHaloCodec(GpuHaloBinding binding) : b_(binding) {}

    ~GpuHaloCodec() override {
        if (!owns_buffers_) return;
        cudaSetDevice(b_.device_id);
        if (d_nodes_) cudaFree(d_nodes_);
        if (d_send_)  cudaFree(d_send_);
        if (d_recv_)  cudaFree(d_recv_);
    }

    core::Index payload_size() const override {
        return static_cast<core::Index>(b_.q);
    }

    void pack(core::span<const core::Index> nodes,
              core::real_t* out, int parity) const override
    {
        const core::Index n = static_cast<core::Index>(nodes.size());
        if (n == 0) return;
        const std::size_t elems = static_cast<std::size_t>(n) *
                                  static_cast<std::size_t>(b_.q);
        reserve(n, elems);

        cudaSetDevice(b_.device_id);
        cudaMemcpyAsync(d_nodes_, nodes.data(),
                        static_cast<std::size_t>(n) * sizeof(core::Index),
                        cudaMemcpyHostToDevice, b_.stream);
        launch_halo_pack(b_.dist->lattice_tag, d_nodes_, n, b_.d_pdf, d_send_,
                         b_.num_nodes, b_.q, parity, b_.stream);
        // 打包结果就是 MPI 的发送缓冲，传输之前必须落到宿主内存。
        cudaMemcpyAsync(out, d_send_, elems * sizeof(core::real_t),
                        cudaMemcpyDeviceToHost, b_.stream);
        cudaStreamSynchronize(b_.stream);
    }

    void unpack(core::span<const core::Index> nodes,
                const core::real_t* in, int parity) override
    {
        const core::Index n = static_cast<core::Index>(nodes.size());
        if (n == 0) return;
        const std::size_t elems = static_cast<std::size_t>(n) *
                                  static_cast<std::size_t>(b_.q);
        reserve(n, elems);

        cudaSetDevice(b_.device_id);
        cudaMemcpyAsync(d_nodes_, nodes.data(),
                        static_cast<std::size_t>(n) * sizeof(core::Index),
                        cudaMemcpyHostToDevice, b_.stream);
        cudaMemcpyAsync(d_recv_, in, elems * sizeof(core::real_t),
                        cudaMemcpyHostToDevice, b_.stream);
        launch_halo_unpack(b_.dist->lattice_tag, d_nodes_, n, d_recv_, b_.d_pdf,
                           b_.d_macro, b_.num_nodes, b_.q, parity, b_.stream);
        // 下一个阶段的碰撞要读这些 ghost 节点，解包必须写完才能继续。
        cudaStreamSynchronize(b_.stream);
    }

private:
    void reserve(core::Index n, std::size_t elems) const
    {
        owns_buffers_ = true;
        cudaSetDevice(b_.device_id);
        if (n > nodes_cap_) {
            if (d_nodes_) cudaFree(d_nodes_);
            d_nodes_ = nullptr;
            cudaMalloc(&d_nodes_, static_cast<std::size_t>(n) * sizeof(core::Index));
            nodes_cap_ = n;
        }
        if (elems > send_cap_) {
            if (d_send_) cudaFree(d_send_);
            d_send_ = nullptr;
            cudaMalloc(&d_send_, elems * sizeof(core::real_t));
            send_cap_ = elems;
        }
        if (elems > recv_cap_) {
            if (d_recv_) cudaFree(d_recv_);
            d_recv_ = nullptr;
            cudaMalloc(&d_recv_, elems * sizeof(core::real_t));
            recv_cap_ = elems;
        }
    }

    GpuHaloBinding b_;
    mutable core::Index*  d_nodes_ = nullptr;
    mutable core::real_t* d_send_  = nullptr;
    mutable core::real_t* d_recv_  = nullptr;
    mutable core::Index   nodes_cap_ = 0;
    mutable std::size_t   send_cap_  = 0;
    mutable std::size_t   recv_cap_  = 0;
    mutable bool          owns_buffers_ = false;
};

} // namespace

// ============================================================================
//  GpuHaloPackStrategy
// ============================================================================

GpuHaloPackStrategy::GpuHaloPackStrategy(std::vector<GpuHaloBinding> bindings)
    : bindings_(std::move(bindings)) {}

std::unique_ptr<IHaloCodec>
GpuHaloPackStrategy::make_codec(SimulationAssembly::Distribution& dist) const
{
    for (const auto& b : bindings_) {
        if (b.dist != &dist) continue;
        // 没有设备副本的分布仍由宿主推进，宿主就是它的权威状态，用宿主 codec
        // 交换才与它的推进位置一致。
        if (b.d_pdf == nullptr) break;
        if (!has_halo_kernel(dist.lattice_tag)) {
            throw std::invalid_argument(
                "halo exchange has no device kernel for " +
                std::string(lattice_name(dist.lattice_tag)) +
                "; run this case with CpuSerial or CpuOmp");
        }
        return std::make_unique<GpuHaloCodec>(b);
    }
    return FullPdfPack{}.make_codec(dist);
}

} // namespace opencal::communication

#endif // OPENCAL_ENABLE_CUDA
