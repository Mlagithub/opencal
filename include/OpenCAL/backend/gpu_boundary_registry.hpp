#pragma once
// ============================================================================
//  gpu_boundary_registry.hpp — device-side boundary kernel table
// ============================================================================
//
//  Each GPU boundary kernel registers itself next to its implementation, so a
//  new kernel costs one registration line and no change to the dispatch code.
//  Entries are keyed by the same BoundaryKind the host registries use; the
//  lattice is part of the key because this table is flat rather than one
//  instantiation per lattice.
//
//  Usage (in a .cu or .hpp file):
//    OPENCAL_REGISTER_GPU_BOUNDARY(BounceBack, D2Q9,
//        bb_d2q9, launch_bounce_back<core::lattice::D2Q9>);

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <optional>
#include <string>

namespace opencal::backend
{

    // ============================================================================
    //  GpuBoundaryLaunchArgs — unified boundary kernel signature
    // ============================================================================

    struct GpuBoundaryLaunchArgs
    {
        core::real_t *d_pdfs;
        core::real_t *d_macro;
        const uint8_t *d_flags;
        const core::Index *d_indices;
        core::Index N_indices;
        core::Index N_total;
        const void *d_params; // per-zone POD params
        const core::real_t
            *d_spatial_field; // ★ reserved: per-node spatially-varying field (nullptr for now)
        int parity;
        core::Index step = 0;
        // 本块拓扑：壁面扫部查邻居要按周期轴回绕，与宿主的 BlockDomain 同义。
        core::Index nx = 1;
        core::Index ny = 1;
        core::Index nz = 1;
        bool per_x = false;
        bool per_y = false;
        bool per_z = false;
    };

    using GpuBoundaryLauncher = void (*)(const GpuBoundaryLaunchArgs &, cudaStream_t);

    // ============================================================================
    //  GpuBoundaryKey / GpuBoundaryEntry
    // ============================================================================

    /// Same key a host registry uses, plus the lattice.  The device table is a
    /// flat container rather than one instantiation per lattice, so the lattice has
    /// to travel in the key instead of in the type.
    using GpuBoundaryKey = core::Key<BoundaryKind, LatticeTag>;

    struct GpuBoundaryEntry
    {
        GpuBoundaryKey key;
        GpuBoundaryLauncher launcher; // function pointer, zero overhead
    };

    // ============================================================================
    //  GpuBoundaryRegistry — shared core::Registry instance
    // ============================================================================

    using GpuBoundaryRegistry = core::Registry<GpuBoundaryKey, std::optional<GpuBoundaryEntry>>;

    /// Find a specific (kind, lattice) entry.  Empty when not registered.
    inline std::optional<GpuBoundaryEntry> find_gpu_boundary(const GpuBoundaryKey &key)
    {
        return GpuBoundaryRegistry::instance().try_create(key);
    }

    /// Number of registered entries.
    inline std::size_t gpu_boundary_count()
    {
        return GpuBoundaryRegistry::instance().size();
    }

} // namespace opencal::backend

// ============================================================================
//  Registration macro
// ============================================================================

/// Register a GPU boundary launcher at static init time.
/// @param Kind        BoundaryKind enumerator (BounceBack, MovingWall, ...)
/// @param LatTag      Lattice enum value (D2Q9, D3Q19, D3Q27, ...)
/// @param Tag         Unique variable name tag (e.g., bb_d2q9)
/// @param Launcher    Function pointer matching GpuBoundaryLauncher signature
#define OPENCAL_REGISTER_GPU_BOUNDARY(Kind, LatTag, Tag, Launcher)                                 \
    OPENCAL_REGISTER_VALUE(                                                                        \
        opencal::backend::GpuBoundaryRegistry::instance(),                                         \
        (opencal::backend::GpuBoundaryKey{opencal::BoundaryKind::Kind,                             \
                                          opencal::LatticeTag::LatTag}),                           \
        (std::optional<opencal::backend::GpuBoundaryEntry>{opencal::backend::GpuBoundaryEntry{     \
            opencal::backend::GpuBoundaryKey{opencal::BoundaryKind::Kind,                          \
                                             opencal::LatticeTag::LatTag},                         \
            Launcher}}),                                                                           \
        Tag)

#endif // OPENCAL_ENABLE_CUDA
