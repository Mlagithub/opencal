#pragma once
// ============================================================================
//  gpu_sweep.hpp — GpuCollisionSweep: ISweep for GPU collision kernels
// ============================================================================
//
//  Type erasure happens HERE — at the Sweep boundary, not inside the kernel.
//  During compile(), dispatch_by_lattice recovers the concrete Lattice type,
//  creates a KernelLauncher (std::function capturing the typed kernel launch),
//  and registers it with the GpuCollisionSweep.  The GPU kernel itself
//  contains zero virtual function calls.

#include <OpenCAL/core/interfaces/ISweep.hpp>
#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>

#ifdef OPENCAL_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#include <functional>
#include <memory>
#include <vector>

namespace opencal::backend {

// ============================================================================
//  GpuCollisionSweep
// ============================================================================

class GpuCollisionSweep : public core::ISweep {
public:
    /// A type-erased kernel launcher for one GPU.
    /// Invoked as launcher(parity, stream) per time step.
    using KernelLauncher = std::function<void(int parity, void* stream)>;

    GpuCollisionSweep() = default;

    ~GpuCollisionSweep() {
#ifdef OPENCAL_ENABLE_CUDA
        for (auto* s : streams_) {
            if (s) {
                cudaStreamDestroy(static_cast<cudaStream_t>(s));
            }
        }
#endif
    }

    // Non-copyable, movable
    GpuCollisionSweep(const GpuCollisionSweep&) = delete;
    GpuCollisionSweep& operator=(const GpuCollisionSweep&) = delete;
    GpuCollisionSweep(GpuCollisionSweep&& other) noexcept
        : launchers_(std::move(other.launchers_))
        , streams_(std::move(other.streams_))
        , dynamics_(std::move(other.dynamics_))
        , syncable_(other.syncable_)
    {
        other.streams_.clear();  // prevent double-free in moved-from destructor
        other.syncable_ = nullptr;
    }
    GpuCollisionSweep& operator=(GpuCollisionSweep&& other) noexcept {
        if (this != &other) {
#ifdef OPENCAL_ENABLE_CUDA
            for (auto* s : streams_) {
                if (s) cudaStreamDestroy(static_cast<cudaStream_t>(s));
            }
#endif
            launchers_ = std::move(other.launchers_);
            streams_ = std::move(other.streams_);
            dynamics_ = std::move(other.dynamics_);
            syncable_ = other.syncable_;
            other.streams_.clear();
            other.syncable_ = nullptr;
        }
        return *this;
    }

    /// Register a GPU's launcher + stream.
    /// Ownership of the stream transfers to GpuCollisionSweep — it will be
    /// destroyed via cudaStreamDestroy in the destructor.
    void add_gpu(KernelLauncher launcher, void* stream) {
        launchers_.push_back(std::move(launcher));
        streams_.push_back(stream);
    }

    /// Set the associated dynamics (for IDeviceSyncable auto-sync).
    /// Called once during compile().  Caches the syncable pointer.
    void set_dynamics(std::shared_ptr<core::IDynamics> dynamics) {
        dynamics_ = std::move(dynamics);
        // Resolve IDeviceSyncable once (dynamic_cast only in compile(), not per step)
        syncable_ = dynamic_cast<IDeviceSyncable*>(dynamics_.get());
    }

    /// Register a callback that re-uploads collision parameters to device memory.
    /// Called by execute() when device_params_dirty() is true, BEFORE the
    /// dirty flag is cleared and BEFORE any GPU launcher runs.
    /// Set once during compile().
    void set_param_uploader(std::function<void()> uploader) {
        param_uploader_ = std::move(uploader);
    }

    // ── ISweep ──────────────────────────────────────────────────────────

    void execute(int parity, core::Index /*step*/) override {
        // Auto-sync device parameters if needed (cold-path check, cached pointer).
        // Upload must happen BEFORE clearing the dirty flag so that if a
        // concurrent set_body_force() call occurs during upload, the dirty
        // flag is set again and the next step re-uploads.
        if (syncable_ && syncable_->device_params_dirty()) {
            if (param_uploader_) {
                param_uploader_();  // re-upload params → device memory
            }
            syncable_->clear_device_params_dirty();
        }
        for (std::size_t g = 0; g < launchers_.size(); ++g) {
            launchers_[g](parity, streams_[g]);
        }
    }

    /// Number of registered GPUs.
    std::size_t gpu_count() const { return launchers_.size(); }

private:
    std::vector<KernelLauncher> launchers_;
    std::vector<void*>          streams_;
    std::shared_ptr<core::IDynamics> dynamics_;
    IDeviceSyncable* syncable_ = nullptr;  // cached, may be null
    std::function<void()> param_uploader_; // re-uploads DeviceDynamics params
};

} // namespace opencal::backend
