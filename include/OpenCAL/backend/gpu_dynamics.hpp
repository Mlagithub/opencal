#pragma once
// ============================================================================
//  gpu_dynamics.hpp — IDeviceSyncable + Device-side dynamics parameter PODs
// ============================================================================
//
//  The POD structs live in core/device_params.hpp so dynamics headers do not
//  depend on backend/.  This header re-exports them and adds the CUDA upload
//  helper used by the cold compile path.

#include <OpenCAL/core/device_params.hpp>

// CUDA 头必须出现在 namespace 之前：放进 namespace 会把 CUDA 的声明关进
// 命名空间里，host 侧 ::cudaXxx 全部变成未声明（C2039）。
#ifdef OPENCAL_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace opencal::backend
{

    // ============================================================================
    //  upload helpers (cold path — called during compile())
    // ============================================================================

#ifdef OPENCAL_ENABLE_CUDA

    template <typename Params>
    Params *upload_device_params(const Params &host_params, cudaStream_t stream = 0)
    {
        Params *d_params = nullptr;
        cudaMalloc(&d_params, sizeof(Params));
        cudaMemcpyAsync(d_params, &host_params, sizeof(Params), cudaMemcpyHostToDevice, stream);
        return d_params;
    }

#endif // OPENCAL_ENABLE_CUDA

} // namespace opencal::backend
