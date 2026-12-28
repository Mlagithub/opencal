#pragma once

// ============================================================================
//  CUDA GPU backend — placeholder (see doc/gpu_backend_design.md)
// ============================================================================
//
//  The CUDA backend is implemented in:
//    include/OpenCAL/backend/gpu_memory.hpp   — DeviceFieldStorage
//    include/OpenCAL/backend/gpu_sweep.hpp    — GpuCollisionSweep
//    include/OpenCAL/backend/gpu_dynamics.hpp — IDeviceSyncable + DeviceXxxParams
//    include/OpenCAL/backend/gpu_collision.cuh — launch_*_kernel
//    src/backend/*.cu                         — kernel implementations
//
//  Enabled via CMake: -DOPENCAL_ENABLE_CUDA=ON

namespace opencal::backend
{

    /// Placeholder namespace tag.  The real CUDA backend types live in the
    /// headers listed above and are only compiled when OPENCAL_ENABLE_CUDA is set.
    struct Cuda
    {
    };

} // namespace opencal::backend
