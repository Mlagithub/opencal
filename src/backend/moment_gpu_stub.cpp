// ============================================================================
//  moment_gpu_stub.cpp — 未启用 CUDA 时 make_moment_gpu_engine 的桩
// ============================================================================
//
//  HOMEEngine::enable_gpu() 无条件调用工厂，因此不在 CUDA 构建里也要有一个
//  定义：返回 nullptr 并给出可操作的原因，让宿主走 CpuSerial/CpuOmp。
//  CUDA 构建中 OpenCAL++ 也带 OPENCAL_ENABLE_CUDA，于是下面的定义消失，
//  由 src/backend/moment_kernels.cu 提供真实实现。

#include <OpenCAL/backend/moment_gpu.hpp>

#if !defined(OPENCAL_ENABLE_CUDA)

namespace opencal::backend
{

    std::unique_ptr<MomentGpuEngine> make_moment_gpu_engine(const MomentGpuConfig &,
                                                            const MomentGpuHostLayers &,
                                                            std::string &error)
    {
        error = "Execution.Backend: this build has no CUDA backend "
                "(OPENCAL_ENABLE_CUDA=OFF); choose CpuSerial or CpuOmp";
        return nullptr;
    }

} // namespace opencal::backend

#endif // !OPENCAL_ENABLE_CUDA
