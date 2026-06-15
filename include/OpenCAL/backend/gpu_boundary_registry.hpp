#pragma once
// ============================================================================
//  gpu_boundary_registry.hpp — Device Boundary Registry
// ============================================================================
//
//  Phase 2: Extends CPU's ComponentFactory pattern to GPU boundaries.
//  Each GPU boundary kernel registers itself via the
//  OPENCAL_REGISTER_GPU_BOUNDARY macro — no modification to existing
//  dispatch code needed.
//
//  Usage (in a .cu or .hpp file):
//    OPENCAL_REGISTER_GPU_BOUNDARY("BounceBack", D2Q9,
//        launch_bounce_back<core::lattice::D2Q9>);

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <cuda_runtime.h>

#include <string>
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
};

using GpuBoundaryLauncher = void (*)(const GpuBoundaryLaunchArgs&, cudaStream_t);

// ============================================================================
//  GpuBoundaryEntry
// ============================================================================

struct GpuBoundaryEntry {
    const char*         name;       // "BounceBack", "MovingWall", ...
    LatticeTag          lattice;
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

    /// Register a GPU boundary launcher for (name, lattice).
    void regist(const char* name, LatticeTag lattice, GpuBoundaryLauncher launcher) {
        entries_.push_back({name, lattice, launcher});
    }

    /// Find a specific (name, lattice) entry.  Returns nullptr if not found.
    const GpuBoundaryEntry* find(const char* name, LatticeTag lattice) const {
        for (auto& e : entries_) {
            if (e.lattice == lattice && std::string(e.name) == name)
                return &e;
        }
        return nullptr;
    }

    /// Find all entries matching a boundary kind (across all lattices).
    std::vector<const GpuBoundaryEntry*> find_all(const char* name) const {
        std::vector<const GpuBoundaryEntry*> result;
        for (auto& e : entries_) {
            if (std::string(e.name) == name)
                result.push_back(&e);
        }
        return result;
    }

    /// Number of registered entries.
    std::size_t size() const { return entries_.size(); }

private:
    GpuBoundaryRegistry() = default;
    std::vector<GpuBoundaryEntry> entries_;
};

} // namespace opencal::backend

// ============================================================================
//  Registration macro
// ============================================================================

/// Register a GPU boundary launcher at static init time.
/// @param Name        Boundary kind string ("BounceBack", "MovingWall", ...)
/// @param LatTag      Lattice enum value (D2Q9, D3Q19, D3Q27, ...)
/// @param Tag         Unique variable name tag (e.g., bb_d2q9)
/// @param Launcher    Function pointer matching GpuBoundaryLauncher signature
#define OPENCAL_REGISTER_GPU_BOUNDARY(Name, LatTag, Tag, Launcher) \
    namespace { \
        static const auto _gpu_bd_##Tag = []{ \
            opencal::backend::GpuBoundaryRegistry::instance() \
                .regist(Name, opencal::LatticeTag::LatTag, Launcher); \
            return 0; \
        }(); \
    }

#endif // OPENCAL_ENABLE_CUDA
