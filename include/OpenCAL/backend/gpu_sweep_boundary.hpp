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
        using BoundaryLauncher = std::function<void(int parity, core::Index step, void *stream)>;

        GpuBoundarySweep() = default;

        /// Bind the compute stream shared by all boundary kernels on this rank's device.
        void set_stream(void *stream)
        {
            stream_ = stream;
        }

        /// Register a boundary operation on the rank's compute stream.
        void add_boundary(BoundaryLauncher launcher, void *stream)
        {
            stream_ = stream;
            launchers_.push_back(std::move(launcher));
        }

        /// Number of registered boundary operations.
        std::size_t count() const
        {
            return launchers_.size();
        }

        /// Marks that the bound distribution uses the 1-pass Bailey Even/Odd
        /// AA-pattern layout (static bounce-back is handled inside the fused
        /// kernel; dynamic boundary launchers continue to index pdf_slot(q, parity)).
        void set_fused_aa(bool enabled) noexcept
        {
            fused_aa_ = enabled;
        }

        bool is_fused_aa() const noexcept
        {
            return fused_aa_;
        }

        // ── ISweep ──────────────────────────────────────────────────────────

        void execute(const core::StepContext &context) override
        {
            // Clear any stale error from previous launches before dispatching.
            cudaGetLastError();
            for (std::size_t i = 0; i < launchers_.size(); ++i)
            {
                launchers_[i](context.parity, context.step, stream_);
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
        void *stream_ = nullptr;
        bool fused_aa_ = false;
    };

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
