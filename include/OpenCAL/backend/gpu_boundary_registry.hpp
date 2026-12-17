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

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <cuda_runtime.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace opencal::backend {

// ============================================================================
//  GpuBoundaryLaunchArgs — unified boundary kernel signature
// ============================================================================

struct GpuBoundaryLaunchArgs {
    core::real_t*       d_pdfs;
    core::real_t*       d_macro;
    const uint8_t*      d_flags;
    const core::Index*  d_indices;
    core::Index         N_indices;
    core::Index         N_total;
    const void*         d_params;         // per-zone POD params
    const core::real_t* d_spatial_field;  // ★ reserved: per-node spatially-varying field (nullptr for now)
    int                 parity;
    // 本块拓扑：壁面扫部查邻居要按周期轴回绕，与宿主的 BlockDomain 同义。
    core::Index         nx = 1;
    core::Index         ny = 1;
    core::Index         nz = 1;
    bool                per_x = false;
    bool                per_y = false;
    bool                per_z = false;
};

using GpuBoundaryLauncher = void (*)(const GpuBoundaryLaunchArgs&, cudaStream_t);

// ============================================================================
//  GpuBoundaryKey / GpuBoundaryEntry
// ============================================================================

/// Same key a host registry uses, plus the lattice.  The device table is a
/// flat container rather than one instantiation per lattice, so the lattice has
/// to travel in the key instead of in the type.
using GpuBoundaryKey = core::Key<BoundaryKind, LatticeTag>;

struct GpuBoundaryEntry {
    GpuBoundaryKey      key;
    GpuBoundaryLauncher launcher;   // function pointer, zero overhead
};

// ============================================================================
//  GpuBoundaryRegistry — Meyer's Singleton
// ============================================================================

class GpuBoundaryRegistry {
public:
    static GpuBoundaryRegistry& instance() {
        static GpuBoundaryRegistry reg;
        return reg;
    }

    /// Register a GPU boundary launcher for (kind, lattice).  Returns false on
    /// a duplicate: two kernels claiming one key means one of them would be
    /// shadowed without anyone noticing.
    bool regist(const GpuBoundaryKey& key, GpuBoundaryLauncher launcher) {
        return entries_
            .emplace(key, GpuBoundaryEntry{key, launcher})
            .second;
    }

    /// Find a specific (kind, lattice) entry.  Returns nullptr if not found.
    const GpuBoundaryEntry* find(const GpuBoundaryKey& key) const {
        const auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : &it->second;
    }

    /// Number of registered entries.
    std::size_t size() const { return entries_.size(); }

private:
    GpuBoundaryRegistry() = default;
    std::map<GpuBoundaryKey, GpuBoundaryEntry> entries_;
};

} // namespace opencal::backend

// ============================================================================
//  Registration macro
// ============================================================================

/// Register a GPU boundary launcher at static init time.
/// @param Kind        BoundaryKind enumerator (BounceBack, MovingWall, ...)
/// @param LatTag      Lattice enum value (D2Q9, D3Q19, D3Q27, ...)
/// @param Tag         Unique variable name tag (e.g., bb_d2q9)
/// @param Launcher    Function pointer matching GpuBoundaryLauncher signature
#define OPENCAL_REGISTER_GPU_BOUNDARY(Kind, LatTag, Tag, Launcher)             \
    namespace {                                                                \
        static const bool _gpu_bd_##Tag = [] {                                 \
            return opencal::backend::GpuBoundaryRegistry::instance().regist(   \
                opencal::backend::GpuBoundaryKey{                              \
                    opencal::BoundaryKind::Kind,                               \
                    opencal::LatticeTag::LatTag},                              \
                Launcher);                                                     \
        }();                                                                   \
    }

#endif // OPENCAL_ENABLE_CUDA
