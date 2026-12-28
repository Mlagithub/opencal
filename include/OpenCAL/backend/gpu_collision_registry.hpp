#pragma once
// ============================================================================
//  gpu_collision_registry.hpp — Device Collision Registry
// ============================================================================
//
//  与 GPU 边界注册表一致，每个 GPU 碰撞模型通过
//  OPENCAL_REGISTER_GPU_COLLISION 宏自行注册，无需修改调度代码。
//
//  Registration lives in gpu_collision_launcher.hpp, which may only be
//  included from translation units compiled by nvcc.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/logger.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace opencal::backend
{

    // ============================================================================
    //  GpuCollisionLaunchArgs — unified collision kernel signature
    // ============================================================================

    struct GpuCollisionLaunchArgs
    {
        core::real_t *d_pdfs;
        core::real_t *d_macro;
        const core::real_t *d_force;  // may be nullptr
        const void *d_params;         // Device*Params POD
        uint64_t *d_err_mask;         // stability error bits
        const core::Index *d_indices; // inner node indices
        core::Index N_nodes;
        core::Index N_stride;
        int parity;
        GpuGatherConfig gather; // offsets vs bounds-checked
    };

    using GpuCollisionLauncher = void (*)(const GpuCollisionLaunchArgs &, cudaStream_t);

    // ============================================================================
    //  GpuCollisionEntry
    // ============================================================================

    struct GpuCollisionEntry
    {
        const char *name; // "BGK", "TRT", "MRT", ...
        LatticeTag lattice;
        GpuCollisionLauncher launcher;    // function pointer, zero overhead
        GpuCollisionParamType param_type; // device parameter POD category
    };

    // ============================================================================
    //  GpuCollisionRegistry — (name, lattice) -> launcher entry
    // ============================================================================

    using GpuCollisionKey = core::Key<std::string, LatticeTag>;
    using GpuCollisionRegistry = core::Registry<GpuCollisionKey, std::optional<GpuCollisionEntry>>;

    /// Find a specific (name, lattice) entry.  Empty when not registered.
    inline std::optional<GpuCollisionEntry> find_gpu_collision(const char *name, LatticeTag lattice)
    {
        return GpuCollisionRegistry::instance().try_create({std::string(name), lattice});
    }

    /// Look up the parameter type for a collision model.  Falls back to Bgk.
    inline GpuCollisionParamType gpu_collision_param_type(const char *name, LatticeTag lattice)
    {
        auto entry = find_gpu_collision(name, lattice);
        return entry ? entry->param_type : GpuCollisionParamType::Bgk;
    }

    /// Number of registered entries.
    inline std::size_t gpu_collision_count()
    {
        return GpuCollisionRegistry::instance().keys().size();
    }

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
