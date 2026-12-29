#pragma once
// ============================================================================
//  gpu_sweep_boundary.hpp — GpuBoundarySweep: ISweep for GPU boundary kernels
// ============================================================================
//
//  Aggregates one or more GpuBoundaryInfo objects (per-zone) and dispatches
//  GPU boundary kernels for BounceBack, MovingWall, and Periodic boundaries.
//  Registered in the Scheduler's Phase B1, replacing CPU BoundarySweep for
//  GPU-compatible boundary types.
//
//  GPU boundaries write directly to device-side PDFs on the compute_stream.
//  Since the collision kernel runs on the same stream, no explicit
//  synchronisation is needed — the stream guarantees ordering.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/io/logger.hpp>

#include <cuda_runtime.h>

#include <functional>
#include <string>
#include <vector>

namespace opencal::backend
{

    // ============================================================================
    //  GpuBoundarySweep
    // ============================================================================

    class GpuBoundarySweep : public core::ISweep
    {
      public:
        /// Per-boundary-op callback: invoked as launcher(parity, stream).
        /// The launcher captures all per-distribution device pointers and calls
        /// the registered GPU boundary kernel directly — matching the
        /// GpuCollisionSweep pattern.
        using BoundaryLauncher = std::function<void(int parity, void *stream)>;

        GpuBoundarySweep() = default;

        /// Register a boundary operation.
        /// @param launcher  Callback that launches one GPU boundary kernel.
        /// @param stream    CUDA stream to launch on (owned by DeviceAssembly).
        void add_boundary(BoundaryLauncher launcher, void *stream)
        {
            launchers_.push_back(std::move(launcher));
            streams_.push_back(stream);
        }

        /// Number of registered boundary operations.
        std::size_t count() const
        {
            return launchers_.size();
        }

        // ── ISweep ──────────────────────────────────────────────────────────

        void execute(int parity, core::Index /*step*/) override
        {
            // Clear any stale error from previous launches before dispatching.
            cudaGetLastError();
            for (std::size_t i = 0; i < launchers_.size(); ++i)
            {
                launchers_[i](parity, streams_[i]);
                // Check launch error immediately so we know which op failed.
                cudaError_t launch_err = cudaGetLastError();
                if (launch_err != cudaSuccess)
                {
                    // A boundary kernel that never launched leaves the wall or
                    // inlet unwritten; continuing would silently produce a
                    // physically wrong step, so this is a device failure.
                    throw DeviceError("GpuBoundarySweep: launcher " + std::to_string(i) +
                                      " failed: " + cudaGetErrorString(launch_err));
                }
            }
        }

      private:
        std::vector<BoundaryLauncher> launchers_;
        std::vector<void *> streams_;
    };

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
