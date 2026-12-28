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

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/interfaces/IStabilitySweep.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>

#ifdef OPENCAL_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace opencal::backend
{

    // ============================================================================
    //  GpuDataFetchPolicy — unified on-demand D2H management (P1+P2+P7)
    // ============================================================================
    //
    //  Manages dirty/clean state for device-side macro and PDF data.  The sweep
    //  marks data as dirty after kernel execution; observers (or checkpoint) trigger
    //  a fetch before reading host-side fields.
    //
    //  Fetch callbacks are set once during compile() and capture the necessary
    //  device pointers, host pointers, stream handles, and byte sizes.

    struct GpuDataFetchPolicy
    {
        bool macros_dirty = false;
        bool pdfs_dirty = false;

        /// Callbacks that perform the actual D2H transfer.
        /// Set during compile(); empty by default (no-op fetch).
        std::function<void()> fetch_macro;
        std::function<void()> fetch_pdf;

        /// Mark all device-side data as dirty (called after kernel execution).
        void mark_all_dirty()
        {
            macros_dirty = true;
            pdfs_dirty = true;
        }

        /// Download macro from device if dirty.  Returns true if a transfer occurred.
        bool fetch_macro_if_needed()
        {
            if (macros_dirty && fetch_macro)
            {
                fetch_macro();
                macros_dirty = false;
                return true;
            }
            return false;
        }

        /// Download PDF from device if dirty.  Returns true if a transfer occurred.
        bool fetch_pdf_if_needed()
        {
            if (pdfs_dirty && fetch_pdf)
            {
                fetch_pdf();
                pdfs_dirty = false;
                return true;
            }
            return false;
        }
    };

    // ============================================================================
    //  GpuStreamingSweep — ISweep for the in-place PDF streaming pass
    // ============================================================================

    class GpuStreamingSweep : public core::ISweep
    {
      public:
        using Launcher = std::function<void(int parity, void *stream)>;

        void add_gpu(Launcher launcher, void *stream)
        {
            launchers_.push_back(std::move(launcher));
            streams_.push_back(stream);
        }

        void execute(int parity, core::Index /*step*/) override
        {
            for (std::size_t g = 0; g < launchers_.size(); ++g)
                launchers_[g](parity, streams_[g]);
        }

      private:
        std::vector<Launcher> launchers_;
        std::vector<void *> streams_;
    };

    // ============================================================================
    //  GpuCollisionSweep
    // ============================================================================

    class GpuCollisionSweep : public core::IStabilitySweep
    {
      public:
        /// A type-erased kernel launcher for one GPU.
        /// Invoked as launcher(parity, stream) per time step.
        using KernelLauncher = std::function<void(int parity, void *stream)>;

        GpuCollisionSweep() : last_error_(std::make_shared<std::uint64_t>(0))
        {
        }

        ~GpuCollisionSweep() = default;

        // Non-copyable, movable
        GpuCollisionSweep(const GpuCollisionSweep &) = delete;
        GpuCollisionSweep &operator=(const GpuCollisionSweep &) = delete;
        GpuCollisionSweep(GpuCollisionSweep &&other) noexcept
            : launchers_(std::move(other.launchers_)), streams_(std::move(other.streams_)),
              scheme_(std::move(other.scheme_)), syncable_(other.syncable_),
              last_error_(std::move(other.last_error_))
        {
            other.streams_.clear(); // prevent double-free in moved-from destructor
            other.syncable_ = nullptr;
        }
        GpuCollisionSweep &operator=(GpuCollisionSweep &&other) noexcept
        {
            if (this != &other)
            {
                launchers_ = std::move(other.launchers_);
                streams_ = std::move(other.streams_);
                scheme_ = std::move(other.scheme_);
                syncable_ = other.syncable_;
                last_error_ = std::move(other.last_error_);
                other.streams_.clear();
                other.syncable_ = nullptr;
            }
            return *this;
        }

        /// Register a GPU's launcher + stream.  The stream is owned by the device
        /// assembly that created it; several sweeps share the same compute stream.
        void add_gpu(KernelLauncher launcher, void *stream)
        {
            launchers_.push_back(std::move(launcher));
            streams_.push_back(stream);
        }

        /// Set the associated update scheme (for IDeviceSyncable auto-sync).
        /// Called once during compile().  Caches the syncable pointer.
        void set_scheme(std::shared_ptr<core::IStepScheme> scheme)
        {
            scheme_ = std::move(scheme);
            // Resolve IDeviceSyncable once (dynamic_cast only in compile(), not per step)
            syncable_ = dynamic_cast<IDeviceSyncable *>(scheme_.get());
        }

        /// Register a callback that re-uploads collision parameters to device memory.
        /// Called by execute() when device_params_dirty() is true, BEFORE the
        /// dirty flag is cleared and BEFORE any GPU launcher runs.
        /// Set once during compile().
        void set_param_uploader(std::function<void()> uploader)
        {
            param_uploader_ = std::move(uploader);
        }

        // ── ISweep ──────────────────────────────────────────────────────────

        void execute(int parity, core::Index /*step*/) override
        {
            // Auto-sync device parameters if needed (cold-path check, cached pointer).
            // Upload must happen BEFORE clearing the dirty flag so that if a
            // concurrent set_body_force() call occurs during upload, the dirty
            // flag is set again and the next step re-uploads.
            if (syncable_ && syncable_->device_params_dirty())
            {
                if (param_uploader_)
                {
                    param_uploader_(); // re-upload params → device memory
                }
                syncable_->clear_device_params_dirty();
            }
            for (std::size_t g = 0; g < launchers_.size(); ++g)
            {
                launchers_[g](parity, streams_[g]);
            }
            // After kernel execution, device-side macro and PDF are ahead of host.
            fetch_policy_.mark_all_dirty();
        }

        /// Number of registered GPUs.
        std::size_t gpu_count() const
        {
            return launchers_.size();
        }

        /// Access the fetch policy (for observer-driven D2H and checkpoint).
        GpuDataFetchPolicy &fetch_policy()
        {
            return fetch_policy_;
        }
        const GpuDataFetchPolicy &fetch_policy() const
        {
            return fetch_policy_;
        }

        /// 显式保存路径不经过观察器的需求门控：把尚未取回的分布与宏观场都
        /// 同步到宿主，否则快照会包含设备已更新而宿主未刷新的数据。脏标记
        /// 保证重复保存同一状态时不会重复传输。
        void sync_host_state() override
        {
            fetch_policy_.fetch_pdf_if_needed();
            fetch_policy_.fetch_macro_if_needed();
        }

        /// 设备侧发散标志的宿主落点。launcher 在同步后把 mask 写进来，scheme 在
        /// 提交点（Swap）读它，与宿主碰撞算子走同一条失败路径。
        std::shared_ptr<std::uint64_t> error_slot() const
        {
            return last_error_;
        }

        // ── IStabilitySweep ─────────────────────────────────────────────────

        std::uint64_t last_error_mask() const override
        {
            return last_error_ ? *last_error_ : 0;
        }

        void reset_error_mask() override
        {
            if (last_error_)
                *last_error_ = 0;
        }

      private:
        std::vector<KernelLauncher> launchers_;
        std::vector<void *> streams_;
        std::shared_ptr<core::IStepScheme> scheme_;
        IDeviceSyncable *syncable_ = nullptr;       // cached, may be null
        std::function<void()> param_uploader_;      // re-uploads DeviceDynamics params
        GpuDataFetchPolicy fetch_policy_;           // on-demand D2H state + callbacks
        std::shared_ptr<std::uint64_t> last_error_; // host mirror of the device mask
    };

} // namespace opencal::backend
