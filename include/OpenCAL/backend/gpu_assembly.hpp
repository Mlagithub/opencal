#pragma once
// ============================================================================
//  gpu_assembly.hpp — Multi-GPU DeviceAssembly + DeviceDistribution
// ============================================================================
//
//  Groups all device-side data for one GPU into a single struct, owned by
//  SimulationAssembly.  Replaces ad-hoc per-distribution DeviceFieldStorage
//  allocation inside compile() (§3b of simulation.cpp).
//
//  Design: gpu_backend_design.md §4 (DeviceMemory)

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_memory.hpp>

#include <cuda_runtime.h>

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace opencal::backend {

// ============================================================================
//  DeviceDistribution — device-side fields for one LBM distribution
// ============================================================================

struct DeviceDistribution {
    /// PDF storage: 2 × Q × N_local (double-buffered for even/odd parity)
    DeviceFieldStorage pdf_storage;

    /// Macro storage: 4 × N_local (rho, ux, uy, [uz])
    DeviceFieldStorage macro_storage;

    /// Force storage: 3 × N_local (optional — only when force field present)
    std::optional<DeviceFieldStorage> force_storage;

    /// Named scalar fields (e.g. temperature for thermal LBM)
    std::unordered_map<std::string, DeviceFieldStorage> scalar_storages;

    DeviceDistribution(DeviceFieldStorage pdf, DeviceFieldStorage macro)
        : pdf_storage(std::move(pdf)), macro_storage(std::move(macro)) {}
};

// ============================================================================
//  DeviceAssembly — all device-side data for one GPU
// ============================================================================

struct DeviceAssembly {
    /// CUDA device ordinal (0 … device_count-1)
    int gpu_id = 0;

    /// Primary stream: collision kernel launches, H2D/D2H transfers.
    /// Halo pack/unpack runs here too: it reads and writes the same device
    /// buffers as the collision, so one stream is what keeps them ordered.
    cudaStream_t compute_stream = nullptr;

    /// One DeviceDistribution per LBM distribution (fluid, thermal, …)
    std::vector<DeviceDistribution> distributions;

    /// Pinned-memory guards for host-side storages (P4).
    /// Lifetime tied to DeviceAssembly — unpin on destruction.
    std::vector<PinnedMemoryGuard> pinned_guards;

    // ── Helpers ──────────────────────────────────────────────────────────

    /// Number of distributions on this GPU.
    std::size_t num_distributions() const { return distributions.size(); }

    /// Access the i-th distribution.
    DeviceDistribution& operator[](std::size_t i) { return distributions[i]; }
    const DeviceDistribution& operator[](std::size_t i) const { return distributions[i]; }
};

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
