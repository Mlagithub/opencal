#pragma once
// ============================================================================
//  gpu_compiler.hpp — GpuCompiler: extracts GPU init from compile() (Phase 2)
// ============================================================================
//
//  Encapsulates DeviceAssembly creation, flag-field upload, gather-offset
//  upload, per-distribution and per-boundary device resource allocation,
//  and sweep assembly — previously ~640 lines of imperative code inline
//  in Simulation::compile().

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_assembly.hpp>
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/backend/gpu_sweep.hpp>
#include <OpenCAL/backend/gpu_sweep_boundary.hpp>
#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <memory>
#include <string>
#include <vector>

namespace opencal {

// fwd
struct SimulationSpec;
struct Distribution;
struct DistributionSpec;

namespace backend {

// ============================================================================
//  GpuDistState — per-GPU, per-distribution device pointers
// ============================================================================

struct GpuDistState {
    core::real_t*           d_pdf   = nullptr;
    core::real_t*           d_macro = nullptr;
    core::real_t*           d_force = nullptr;
    std::shared_ptr<void>   d_params;
    std::shared_ptr<uint64_t> d_err_mask;
    std::shared_ptr<core::Index> d_inner_idx;
    const uint8_t*          d_flags = nullptr;
};

// ============================================================================
//  GpuCompiler
// ============================================================================

class GpuCompiler {
public:
    /// Construct and create DeviceAssemblies + CUDA streams for each GPU.
    GpuCompiler(SimulationSpec& spec,
                const domain::IndexLists& index_lists,
                int gpu_count);

    // ── One-time uploads ──

    /// Upload flag field to device (shared across all distributions / GPUs).
    void upload_flag_field(const domain::FlagField& flags);

    /// Upload NeighborOffsets to __constant__ memory for the given lattice.
    void upload_gather_offsets(LatticeTag lattice_tag);

    // ── Per-distribution ──

    struct DistributionGpuResources {
        std::vector<GpuDistState> states;  // one per GPU
        core::Index N_inner = 0;
    };

    /// Allocate device fields, upload params/indices/error mask.
    DistributionGpuResources compile_distribution(
        Distribution& d,
        const DistributionSpec& spec,
        core::Index N_total);

    // ── Per-boundary ──

    struct BoundaryGpuResources {
        GpuBoundaryLauncher         launcher = nullptr;
        std::shared_ptr<core::Index> d_indices;
        core::Index                 N_indices = 0;
        std::shared_ptr<void>       d_params;
    };

    /// Look up GpuBoundaryRegistry, upload indices + zone params.
    BoundaryGpuResources compile_boundary(
        const preprocessing::ZoneDescriptor& zd,
        LatticeTag lattice_tag,
        core::Index N_total);

    // ── Sweep assembly ──

    /// Build a GpuCollisionSweep with launchers, param uploader, and D2H fetch policy.
    std::shared_ptr<GpuCollisionSweep> build_collision_sweep(
        DistributionGpuResources& res,
        LatticeTag lattice_tag,
        const std::string& collision_type,
        Distribution& d,
        const SimulationSpec& s);

    /// Build a GpuBoundarySweep from compiled boundary resources.
    std::shared_ptr<GpuBoundarySweep> build_boundary_sweep(
        std::vector<BoundaryGpuResources>& boundaries);

    // ── Accessors ──

    std::vector<DeviceAssembly>& device_assemblies() { return device_assemblies_; }
    std::shared_ptr<uint8_t> d_flags_guard() { return d_flags_guard_; }

private:
    SimulationSpec& spec_;
    const domain::IndexLists& index_lists_;
    int gpu_count_;
    std::vector<DeviceAssembly> device_assemblies_;
    std::shared_ptr<uint8_t> d_flags_guard_;
    bool flag_field_uploaded_ = false;
};

} // namespace backend
} // namespace opencal

#endif // OPENCAL_ENABLE_CUDA
