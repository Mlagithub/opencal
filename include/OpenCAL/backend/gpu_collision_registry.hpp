#pragma once
// ============================================================================
//  gpu_collision_registry.hpp — Device Collision Registry
// ============================================================================
//
//  Phase 2: Extends the GpuBoundaryRegistry pattern to collision models.
//  Each GPU collision model registers itself via the
//  OPENCAL_REGISTER_GPU_COLLISION macro — no modification to existing
//  dispatch code needed.
//
//  Usage (in a .cu or .hpp file compiled by nvcc):
//    OPENCAL_REGISTER_GPU_COLLISION("BGK", D2Q9, bgk_d2q9,
//        launch_gpu_bgk_collision<core::lattice::D2Q9>);

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/io/logger.hpp>
#include <cuda_runtime.h>

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace opencal::backend {

// ============================================================================
//  GpuCollisionLaunchArgs — unified collision kernel signature
// ============================================================================

struct GpuCollisionLaunchArgs {
    core::real_t*       d_pdfs;
    core::real_t*       d_macro;
    const core::real_t* d_force;       // may be nullptr
    const void*         d_params;      // Device*Params POD
    uint64_t*           d_err_mask;    // stability error bits
    const core::Index*  d_indices;     // inner node indices
    core::Index         N_nodes;
    core::Index         N_stride;
    int                 parity;
};

using GpuCollisionLauncher = void (*)(const GpuCollisionLaunchArgs&, cudaStream_t);

// ============================================================================
//  GpuCollisionParamType — device parameter POD category
// ============================================================================
//  Each collision model maps to one of these device parameter types.
//  gpu_compiler.cpp uses this (instead of a fragile string chain) to construct
//  and upload the correct parameter POD for the GPU kernel.

enum class GpuCollisionParamType : int {
    Bgk,           // DeviceBgkParams  (BGK, Regularized, Smagorinsky, Wale, CentralMoment)
    Trt,           // DeviceTrtParams
    Mrt,           // DeviceMrtParams
    Cumulant,      // DeviceCumulantParams
};

// ============================================================================
//  GpuCollisionEntry
// ============================================================================

struct GpuCollisionEntry {
    const char*            name;        // "BGK", "TRT", "MRT", ...
    LatticeTag             lattice;
    GpuCollisionLauncher   launcher;    // function pointer, zero overhead
    GpuCollisionParamType  param_type;  // device parameter POD category
};

// ============================================================================
//  GpuCollisionRegistry — (name, lattice) -> launcher entry
// ============================================================================

using GpuCollisionKey = std::pair<std::string, LatticeTag>;
using GpuCollisionRegistry =
    core::Registry<GpuCollisionKey, std::optional<GpuCollisionEntry>>;

inline GpuCollisionRegistry& gpu_collision_registry()
{
    return GpuCollisionRegistry::instance();
}

/// Find a specific (name, lattice) entry.  Empty when not registered.
inline std::optional<GpuCollisionEntry>
find_gpu_collision(const char* name, LatticeTag lattice)
{
    return gpu_collision_registry().try_create({std::string(name), lattice});
}

/// Look up the parameter type for a collision model.  Falls back to Bgk.
inline GpuCollisionParamType gpu_collision_param_type(const char* name,
                                                     LatticeTag lattice)
{
    auto entry = find_gpu_collision(name, lattice);
    return entry ? entry->param_type : GpuCollisionParamType::Bgk;
}

/// Number of registered entries.
inline std::size_t gpu_collision_count()
{
    return gpu_collision_registry().keys().size();
}

} // namespace opencal::backend

// ============================================================================
//  Generic collision launcher (shared by all per-model registration headers)
// ============================================================================
//
//  Uses adaptive thread count: 128 for D2Q9 (fewer nodes, lower register
//  pressure), 256 for D3Q19/D3Q27 — consistent with GPU boundary kernels
//  and __launch_bounds__(256, 2).

#include <OpenCAL/backend/gpu_collision.cuh>

namespace opencal::backend {

/// Composed collision entry — 统一 6 参数路径,
/// 委托给 launch_composed_collision_kernel (统一 6 参数路径)。
template <typename Lattice, typename ComposedCollision>
inline void launch_composed_collision_entry(const GpuCollisionLaunchArgs& args, cudaStream_t stream) {
    int threads = (Lattice::Q <= 9) ? 128 : 256;
    int blocks = (static_cast<int>(args.N_nodes) + threads - 1) / threads;
    launch_composed_collision_kernel<Lattice, ComposedCollision>
        <<<blocks, threads, 0, stream>>>(
            args.d_pdfs, args.d_macro, args.d_force, args.d_params,
            args.d_err_mask, args.d_indices, args.N_nodes, args.N_stride, args.parity);
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        OPENCAL_ERROR("Composed collision kernel launch failed: ",
                      cudaGetErrorName(launch_err), " — ",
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
#define OPENCAL_REGISTER_GPU_COLLISION(Name, LatTag, Tag, Launcher, ParamType) \
    namespace { \
        static const bool _gpu_col_##Tag = []{ \
            opencal::backend::gpu_collision_registry().regist_value( \
                {std::string(Name), opencal::LatticeTag::LatTag}, \
                opencal::backend::GpuCollisionEntry{ \
                    Name, opencal::LatticeTag::LatTag, Launcher, \
                    opencal::backend::GpuCollisionParamType::ParamType}); \
            return true; \
        }(); \
    }

#endif // OPENCAL_ENABLE_CUDA
