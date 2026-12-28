#pragma once
// ============================================================================
//  gpu_halo_codec.hpp — halo codec bound to a distribution's device state
// ============================================================================
//
//  GPU 后端里分布函数只在设备上是最新的：宿主的 pdf 存储要等观测或断点才
//  D2H 下来。因此 halo 交换不能走宿主 codec —— 那会把上一步的副本发出去，
//  块之间的数据停在开始时。这里把 IHaloCodec 绑到设备指针上：打包在设备上
//  做，经页锁定/普通宿主缓冲过 MPI，解包再写回设备。
//
//  传输层与拓扑（MpiHaloExchange / IHaloTransport / MpiBlockInfo）完全复用，
//  所以这个 codec 只负责“值从哪来、写到哪去”，不碰通信。

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_pdf_mirror.hpp>
#include <OpenCAL/communication/gpu_halo_stream.hpp>
#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/types.hpp>

#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

namespace opencal::pipeline::pdf
{

    /// 一个分布在设备上的状态。d_pdf 为空表示该分布没有设备副本，halo 仍由宿主
    /// 推进（那条路径本来就以宿主为权威）。
    struct GpuHaloBinding
    {
        const SimulationAssembly::Distribution *dist = nullptr;
        int device_id = 0;
        /// 计算流：halo 打包读取它刚写好的分布，解包写入的 ghost 由它继续消费。
        cudaStream_t stream = nullptr;
        /// 独立 halo 流与双向事件；为空时退回到计算流上顺序执行。
        std::shared_ptr<communication::GpuHaloStream> halo;
        core::real_t *d_pdf = nullptr;
        /// Ping-pong holder used by the fused GPU step; when set, the codec
        /// always reads/writes the active buffer instead of the fixed pointer.
        std::shared_ptr<backend::GpuPdfMirror> pdf_mirror;
        core::real_t *d_macro = nullptr;
        core::Index num_nodes = 0;
        int q = 0;

        core::real_t *current_pdf() const noexcept
        {
            return pdf_mirror ? pdf_mirror->current_ptr() : d_pdf;
        }
    };

    // ============================================================================
    //  GpuHaloPackStrategy — 设备 codec 的构造入口
    // ============================================================================

    class GpuHaloPackStrategy final : public IHaloPackStrategy
    {
      public:
        /// 打包方式与宿主一致由 FullPdfPack 定义：每节点 Q 个值。只支持这一种，
        /// 因为设备内核按分布函数交换；宏观量打包的接收端要重建 f_eq，没有对应
        /// 的设备路径。
        explicit GpuHaloPackStrategy(std::vector<GpuHaloBinding> bindings);

        std::unique_ptr<communication::IHaloCodec> make_codec(
            SimulationAssembly::Distribution &dist) const override;

        core::Index elements_per_node(int q, int /*D*/) const override
        {
            return static_cast<core::Index>(q);
        }

      private:
        std::vector<GpuHaloBinding> bindings_;
    };

} // namespace opencal::pipeline::pdf

#endif // OPENCAL_ENABLE_CUDA
