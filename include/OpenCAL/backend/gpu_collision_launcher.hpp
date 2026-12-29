#pragma once
// ============================================================================
//  gpu_collision_launcher.hpp — CUDA collision launcher and registration macro
// ============================================================================
//
//  The registry in gpu_collision_registry.hpp stays host-includable so tools
//  and tests can query which rules have device kernels.  The generic launcher
//  and the registration macro contain <<<...>>> launch syntax and therefore
//  live here, in a header included only by translation units compiled by nvcc.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_collision_registry.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/logger.hpp>

#include <cuda_runtime.h>

#include <string>

// ============================================================================
//  Generic collision launcher (shared by all per-model registration headers)
// ============================================================================
//
//  Uses adaptive thread count: 128 for D2Q9 (fewer nodes, lower register
//  pressure), 256 for D3Q19/D3Q27 — consistent with GPU boundary kernels
//  and __launch_bounds__(256, 2).

namespace opencal::backend
{

    /// Composed collision entry — 统一 6 参数路径,
    /// 委托给 launch_composed_collision_kernel (统一 6 参数路径)。
    template <typename Lattice, typename ComposedCollision>
    inline void launch_composed_collision_entry(const GpuCollisionLaunchArgs &args,
                                                cudaStream_t stream)
    {
        int threads = (Lattice::Q <= 9) ? 128 : 256;
        int blocks = (static_cast<int>(args.N_nodes) + threads - 1) / threads;
        launch_composed_collision_kernel<Lattice, ComposedCollision>
            <<<blocks, threads, 0, stream>>>(args.d_pdfs, args.d_macro, args.d_force, args.d_params,
                                             args.d_err_mask, args.d_indices, args.N_nodes,
                                             args.N_stride, args.parity, args.gather);
        cudaError_t launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess)
        {
            // A failed launch means the collision step never ran; logging and
            // continuing would advance the clock on stale state.  Report it as
            // a device failure so the run terminates with DeviceError.
            throw DeviceError(std::string("composed collision kernel launch failed: ") +
                              cudaGetErrorName(launch_err) + " — " +
                              cudaGetErrorString(launch_err));
        }
    }

} // namespace opencal::backend

// ============================================================================
//  Registration macro
// ============================================================================

/// Register a GPU collision launcher at static init time.
/// @param Name        Collision type string ("BGK", "TRT", ...)
/// @param LatTag      Lattice enum value (D2Q9, D3Q19, D3Q27, ...)
/// @param Tag         Unique variable name tag (e.g., bgk_d2q9)
/// @param Launcher    Function pointer matching GpuCollisionLauncher signature
/// @param ParamType   GpuCollisionParamType enum (Bgk, Trt, Mrt, Cumulant)
#define OPENCAL_REGISTER_GPU_COLLISION(Name, LatTag, Tag, Launcher, ParamType)                     \
    OPENCAL_REGISTER_VALUE(                                                                        \
        opencal::backend::GpuCollisionRegistry::instance(),                                        \
        (opencal::backend::GpuCollisionKey{std::string(Name), opencal::LatticeTag::LatTag}),       \
        (std::optional<opencal::backend::GpuCollisionEntry>{                                       \
            opencal::backend::GpuCollisionEntry{Name, opencal::LatticeTag::LatTag, Launcher,       \
                                                opencal::GpuCollisionParamType::ParamType}}),      \
        Tag)

#endif // OPENCAL_ENABLE_CUDA
