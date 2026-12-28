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
#include <OpenCAL/communication/gpu_halo_stream.hpp>

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace opencal::backend
{

    // ============================================================================
    //  DeviceDistribution — device-side fields for one LBM distribution
    // ============================================================================

    /// Whether a distribution's collision model has a device kernel and therefore
    /// gets a device mirror at compile time.  Snapshot restore walks the host
    /// distributions in the same order to copy restored data into those mirrors;
    /// both callers must read this one predicate or their indices can drift apart.
    inline bool collision_has_device_mirror(const std::string &collision_type)
    {
        return collision_type == "BGK" || collision_type == "TRT" || collision_type == "MRT" ||
               collision_type == "Cumulant" || collision_type == "Regularized" ||
               collision_type == "Smagorinsky" || collision_type == "Wale" ||
               collision_type == "CentralMoment";
    }

    struct DeviceDistribution
    {
        /// PDF storage: 2 × Q × N_local (double-buffered for even/odd parity)
        DeviceFieldStorage pdf_storage;

        /// Macro storage: 4 × N_local (rho, ux, uy, [uz])
        DeviceFieldStorage macro_storage;

        /// Force storage: 3 × N_local (optional — only when force field present)
        std::optional<DeviceFieldStorage> force_storage;

        /// Named scalar fields (e.g. temperature for thermal LBM)
        std::unordered_map<std::string, DeviceFieldStorage> scalar_storages;

        /// Device-side stability error mask accumulated by collision kernels.
        /// Reset at the start of every step by whichever collision sweep runs.
        std::shared_ptr<std::uint64_t> error_mask;

        DeviceDistribution(DeviceFieldStorage pdf, DeviceFieldStorage macro)
            : pdf_storage(std::move(pdf)), macro_storage(std::move(macro))
        {
        }
    };

    // ============================================================================
    //  DeviceAssembly — all device-side data for one GPU
    // ============================================================================

    struct DeviceAssembly
    {
        DeviceAssembly() = default;
        ~DeviceAssembly()
        {
            if (compute_stream != nullptr)
                cudaStreamDestroy(compute_stream);
        }
        DeviceAssembly(const DeviceAssembly &) = delete;
        DeviceAssembly &operator=(const DeviceAssembly &) = delete;
        DeviceAssembly(DeviceAssembly &&other) noexcept
            : gpu_id(other.gpu_id), compute_stream(other.compute_stream),
              halo_stream(std::move(other.halo_stream)),
              distributions(std::move(other.distributions)),
              pinned_guards(std::move(other.pinned_guards))
        {
            other.compute_stream = nullptr;
        }
        DeviceAssembly &operator=(DeviceAssembly &&other) noexcept
        {
            if (this != &other)
            {
                if (compute_stream != nullptr)
                    cudaStreamDestroy(compute_stream);
                gpu_id = other.gpu_id;
                compute_stream = other.compute_stream;
                halo_stream = std::move(other.halo_stream);
                distributions = std::move(other.distributions);
                pinned_guards = std::move(other.pinned_guards);
                other.compute_stream = nullptr;
            }
            return *this;
        }

        /// CUDA device ordinal (0 … device_count-1)
        int gpu_id = 0;

        /// Primary stream: collision kernel launches, H2D/D2H transfers.
        cudaStream_t compute_stream = nullptr;

        /// Dedicated halo stream and the two events ordering it against
        /// compute_stream.  Shared with the halo codecs bound to this device so
        /// their pack/unpack kernels use the same dependency points.
        std::shared_ptr<communication::GpuHaloStream> halo_stream;

        /// One DeviceDistribution per LBM distribution (fluid, thermal, …)
        std::vector<DeviceDistribution> distributions;

        /// Pinned-memory guards for host-side storages (P4).
        /// Lifetime tied to DeviceAssembly — unpin on destruction.
        std::vector<PinnedMemoryGuard> pinned_guards;

        // ── Helpers ──────────────────────────────────────────────────────────

        /// Number of distributions on this GPU.
        std::size_t num_distributions() const
        {
            return distributions.size();
        }

        /// Access the i-th distribution.
        DeviceDistribution &operator[](std::size_t i)
        {
            return distributions[i];
        }
        const DeviceDistribution &operator[](std::size_t i) const
        {
            return distributions[i];
        }
    };

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
