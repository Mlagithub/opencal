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
    //  GpuDataFetchPolicy — scoped per-(block, distribution, field) D2H control
    // ============================================================================
    //
    //  Tracks dirty state per `(block_ordinal, distribution)` and field bitmask
    //  so sparse probes can fetch only requested nodes or ranges without
    //  downloading the entire block or falsely clearing full-field dirty bits.

    inline constexpr std::uint32_t kGpuFieldMacro = 1u << 0;
    inline constexpr std::uint32_t kGpuFieldPdf = 1u << 1;

    struct GpuDataFetchPolicy
    {
        std::size_t block_ordinal = 0;
        std::size_t distribution = 0;
        std::uint32_t dirty_fields = 0;

        /// Callbacks that perform full-field or partial D2H transfers.
        /// Set during compile(); empty by default (no-op fetch).
        std::function<void()> fetch_macro;
        std::function<void(core::span<const core::Index>)> fetch_macro_nodes;
        std::function<void(core::Index, core::Index)> fetch_macro_range;
        std::function<void()> fetch_pdf;

        bool is_field_dirty(std::uint32_t field_bit) const noexcept
        {
            return (dirty_fields & field_bit) != 0;
        }

        void mark_field_dirty(std::uint32_t field_bit) noexcept
        {
            dirty_fields |= field_bit;
        }

        void clear_field_dirty(std::uint32_t field_bit) noexcept
        {
            dirty_fields &= ~field_bit;
        }

        /// Mark all device-side fields for this block/distribution as dirty.
        void mark_all_dirty() noexcept
        {
            dirty_fields |= kGpuFieldMacro | kGpuFieldPdf;
        }

        /// Download the requested sparse macro nodes without clearing the
        /// full-field dirty bit (a later snapshot on the same step still syncs
        /// the entire block).
        bool fetch_macro_nodes_if_needed(core::span<const core::Index> nodes)
        {
            if (nodes.empty() || !is_field_dirty(kGpuFieldMacro))
                return false;
            if (fetch_macro_nodes)
            {
                fetch_macro_nodes(nodes);
                return true;
            }
            return fetch_macro_if_needed();
        }

        /// Download the contiguous macro range `[begin, end)` without clearing
        /// the full-field dirty bit.
        bool fetch_macro_range_if_needed(core::Index begin, core::Index end)
        {
            if (begin >= end || !is_field_dirty(kGpuFieldMacro))
                return false;
            if (fetch_macro_range)
            {
                fetch_macro_range(begin, end);
                return true;
            }
            return fetch_macro_if_needed();
        }

        /// Download full macro field from device if dirty.
        bool fetch_macro_if_needed()
        {
            if (is_field_dirty(kGpuFieldMacro) && fetch_macro)
            {
                fetch_macro();
                clear_field_dirty(kGpuFieldMacro);
                return true;
            }
            return false;
        }

        /// Download full PDF field from device if dirty.
        bool fetch_pdf_if_needed()
        {
            if (is_field_dirty(kGpuFieldPdf) && fetch_pdf)
            {
                fetch_pdf();
                clear_field_dirty(kGpuFieldPdf);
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

        void set_launcher(Launcher launcher, void *stream)
        {
            launcher_ = std::move(launcher);
            stream_ = stream;
        }

        void execute(const core::StepContext &context) override
        {
            if (launcher_)
                launcher_(context.parity, stream_);
        }

      private:
        Launcher launcher_;
        void *stream_ = nullptr;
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
            : launcher_(std::move(other.launcher_)), stream_(other.stream_),
              scheme_(std::move(other.scheme_)), syncable_(other.syncable_),
              param_uploader_(std::move(other.param_uploader_)),
              fetch_policy_(std::move(other.fetch_policy_)),
              last_error_(std::move(other.last_error_))
        {
            other.stream_ = nullptr;
            other.syncable_ = nullptr;
        }
        GpuCollisionSweep &operator=(GpuCollisionSweep &&other) noexcept
        {
            if (this != &other)
            {
                launcher_ = std::move(other.launcher_);
                stream_ = other.stream_;
                scheme_ = std::move(other.scheme_);
                syncable_ = other.syncable_;
                param_uploader_ = std::move(other.param_uploader_);
                fetch_policy_ = std::move(other.fetch_policy_);
                last_error_ = std::move(other.last_error_);
                other.stream_ = nullptr;
                other.syncable_ = nullptr;
            }
            return *this;
        }

        /// Bind the rank's single device launcher and compute stream.
        void set_launcher(KernelLauncher launcher, void *stream)
        {
            launcher_ = std::move(launcher);
            stream_ = stream;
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

        void execute(const core::StepContext &context) override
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
            if (launcher_)
                launcher_(context.parity, stream_);
            // After kernel execution, device-side macro and PDF are ahead of host.
            fetch_policy_.mark_all_dirty();
        }

        /// Whether a device launcher has been bound to this sweep.
        bool has_launcher() const
        {
            return static_cast<bool>(launcher_);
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
        KernelLauncher launcher_;
        void *stream_ = nullptr;
        std::shared_ptr<core::IStepScheme> scheme_;
        IDeviceSyncable *syncable_ = nullptr;       // cached, may be null
        std::function<void()> param_uploader_;      // re-uploads DeviceDynamics params
        GpuDataFetchPolicy fetch_policy_;           // on-demand D2H state + callbacks
        std::shared_ptr<std::uint64_t> last_error_; // host mirror of the device mask
    };

} // namespace opencal::backend
