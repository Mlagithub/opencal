#pragma once
// ============================================================================
//  gpu_zero_gradient.hpp — GPU ZeroGradientOutlet boundary registration
// ============================================================================
//
//  与宿主 ZeroGradientOutlet 同义：把出口节点的整条分布抄成内侧相邻节点
//  的分布。参数由调用方按 DeviceZeroGradientParams 打包上传。

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

namespace opencal::boundaries::pdf::inlet_outlet::outflow
{

    template <typename Lattice>
    void launch_gpu_zero_gradient(const backend::GpuBoundaryLaunchArgs &args, cudaStream_t stream)
    {
        if (args.d_params == nullptr)
            return;
        int threads = (Lattice::Q <= 9) ? 128 : 256;
        int blocks = (static_cast<int>(args.N_indices) + threads - 1) / threads;
        // 参数留在设备上，核里取值：启动线程只做 <<<>>>，不解引用设备指针。
        const auto *params = static_cast<const backend::DeviceZeroGradientParams *>(args.d_params);
        backend::launch_zero_gradient_kernel<Lattice><<<blocks, threads, 0, stream>>>(
            args.d_pdfs, args.d_indices, args.N_indices, args.N_total, params, args.parity);
    }

} // namespace opencal::boundaries::pdf::inlet_outlet::outflow

// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_GPU_BOUNDARY(ZeroGradientOutlet, D2Q9, zg_d2q9,
                              opencal::boundaries::pdf::inlet_outlet::outflow::
                                  launch_gpu_zero_gradient<opencal::core::lattice::D2Q9>);
OPENCAL_REGISTER_GPU_BOUNDARY(ZeroGradientOutlet, D3Q19, zg_d3q19,
                              opencal::boundaries::pdf::inlet_outlet::outflow::
                                  launch_gpu_zero_gradient<opencal::core::lattice::D3Q19>);
OPENCAL_REGISTER_GPU_BOUNDARY(ZeroGradientOutlet, D3Q27, zg_d3q27,
                              opencal::boundaries::pdf::inlet_outlet::outflow::
                                  launch_gpu_zero_gradient<opencal::core::lattice::D3Q27>);
// NOLINTEND(cert-err58-cpp)

#endif // OPENCAL_ENABLE_CUDA
