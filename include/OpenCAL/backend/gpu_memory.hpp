#pragma once
// ============================================================================
//  gpu_memory.hpp — Device-side field storage
// ============================================================================
//
//  Keeps domain/ and core/ modules CUDA-free.  DeviceFieldStorage is an
//  independent class that owns device memory and transfers data to / from
//  the host-side domain::FieldStorage.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>

#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/io/logger.hpp>

#include <cuda_runtime.h>

// ============================================================================
//  OPENCAL_CUDA_CHECK — check CUDA API return value; log + throw/abort on error.
//  Use in any TU that includes gpu_memory.hpp.
// ============================================================================
#define OPENCAL_CUDA_CHECK(call, context)                                                          \
    do                                                                                             \
    {                                                                                              \
        cudaError_t _e = (call);                                                                   \
        if (_e != cudaSuccess)                                                                     \
        {                                                                                          \
            OPENCAL_ERROR("CUDA error in ", context, ": ", cudaGetErrorString(_e),                 \
                          " (code=", static_cast<int>(_e), ")");                                   \
            ASSERT_ENSURE(false, MemoryAllocationFailed, context, cudaGetErrorString(_e));         \
        }                                                                                          \
    } while (0)

#endif // OPENCAL_ENABLE_CUDA

#include <cstddef>
#include <utility>

namespace opencal::backend
{

    // ============================================================================
    //  DeviceFieldStorage — owning device-side field container
    // ============================================================================

    class DeviceFieldStorage
    {
      public:
#ifdef OPENCAL_ENABLE_CUDA
        DeviceFieldStorage(core::Index num_nodes, core::Index num_components, int device_id = 0);
        ~DeviceFieldStorage();

        DeviceFieldStorage(const DeviceFieldStorage &) = delete;
        DeviceFieldStorage &operator=(const DeviceFieldStorage &) = delete;

        DeviceFieldStorage(DeviceFieldStorage &&other) noexcept
            : ptr_(other.ptr_), num_nodes_(other.num_nodes_),
              num_components_(other.num_components_), device_id_(other.device_id_)
        {
            other.ptr_ = nullptr;
            other.num_nodes_ = 0;
            other.num_components_ = 0;
        }

        DeviceFieldStorage &operator=(DeviceFieldStorage &&other) noexcept
        {
            if (this != &other)
            {
                if (ptr_)
                    cudaFree(ptr_);
                ptr_ = other.ptr_;
                num_nodes_ = other.num_nodes_;
                num_components_ = other.num_components_;
                device_id_ = other.device_id_;
                other.ptr_ = nullptr;
                other.num_nodes_ = 0;
                other.num_components_ = 0;
            }
            return *this;
        }

        static DeviceFieldStorage from_host(const domain::FieldStorage &src, int device_id,
                                            cudaStream_t stream = 0);
        void copy_to_host(domain::FieldStorage &dst, cudaStream_t stream = 0) const;
        /// Overwrite this device buffer from a host field with the same layout.
        void copy_from_host(const domain::FieldStorage &src, cudaStream_t stream = 0);
        /// Same, for a host buffer that is not a FieldStorage (scalar views).
        void copy_from_host(const core::real_t *src, core::Index num_nodes);
        void copy_to_peer(DeviceFieldStorage &dst, cudaStream_t stream = 0) const;

        core::real_t *data()
        {
            return ptr_;
        }
        const core::real_t *data() const
        {
            return ptr_;
        }
        core::real_t *component(core::Index c)
        {
            return ptr_ + c * num_nodes_;
        }
        const core::real_t *component(core::Index c) const
        {
            return ptr_ + c * num_nodes_;
        }

        core::Index num_nodes() const
        {
            return num_nodes_;
        }
        core::Index num_components() const
        {
            return num_components_;
        }
        int device_id() const
        {
            return device_id_;
        }
        bool valid() const
        {
            return ptr_ != nullptr;
        }
        std::size_t size_bytes() const
        {
            return static_cast<std::size_t>(num_nodes_) *
                   static_cast<std::size_t>(num_components_) * sizeof(core::real_t);
        }

      private:
        core::real_t *ptr_ = nullptr;
        core::Index num_nodes_ = 0, num_components_ = 0;
        int device_id_ = 0;
#else
        // Non-CUDA stub — never instantiated, just a placeholder
        DeviceFieldStorage() = default;
#endif
    };

    // ============================================================================
    //  PinnedMemoryGuard — RAII wrapper for cudaHostRegister / cudaHostUnregister
    // ============================================================================
    //
    //  Registers an existing host allocation as pinned (page-locked) memory,
    //  accelerating host↔device transfers by 3–5×.  The guard automatically
    //  unregisters on destruction.
    //
    //  On WSL2 / Windows, some memory types are not pinnable — the guard degrades
    //  gracefully (pinned_ == false) and transfers fall back to pageable bandwidth.

#ifdef OPENCAL_ENABLE_CUDA
    struct PinnedMemoryGuard
    {
        void *ptr = nullptr;
        std::size_t bytes = 0;
        bool pinned = false;

        PinnedMemoryGuard() = default;

        /// Register an existing host allocation.  Non-fatal on failure.
        static PinnedMemoryGuard pin(domain::FieldStorage &fs)
        {
            PinnedMemoryGuard g;
            g.ptr = static_cast<void *>(fs.data());
            g.bytes = static_cast<std::size_t>(fs.padded_nodes()) *
                      static_cast<std::size_t>(fs.num_components()) * sizeof(core::real_t);
            if (g.ptr && g.bytes > 0)
            {
                cudaError_t err = cudaHostRegister(g.ptr, g.bytes, cudaHostRegisterDefault);
                if (err == cudaSuccess)
                {
                    g.pinned = true;
                }
                else if (err == cudaErrorInvalidValue)
                {
                    cudaGetLastError();
                    // WSL2 / Windows: memory type not pinnable → fall back silently
                    OPENCAL_DEBUG("cudaHostRegister: memory type not pinnable "
                                  "(bytes=",
                                  g.bytes, "), using pageable transfer");
                }
                else
                {
                    OPENCAL_WARN("cudaHostRegister failed (bytes=", g.bytes,
                                 "): ", cudaGetErrorString(err));
                }
            }
            return g;
        }

        ~PinnedMemoryGuard()
        {
            if (pinned && ptr)
            {
                cudaHostUnregister(ptr);
            }
        }

        PinnedMemoryGuard(const PinnedMemoryGuard &) = delete;
        PinnedMemoryGuard &operator=(const PinnedMemoryGuard &) = delete;

        PinnedMemoryGuard(PinnedMemoryGuard &&other) noexcept
            : ptr(other.ptr), bytes(other.bytes), pinned(other.pinned)
        {
            other.pinned = false;
            other.ptr = nullptr;
        }

        PinnedMemoryGuard &operator=(PinnedMemoryGuard &&other) noexcept
        {
            if (this != &other)
            {
                if (pinned && ptr)
                    cudaHostUnregister(ptr);
                ptr = other.ptr;
                bytes = other.bytes;
                pinned = other.pinned;
                other.pinned = false;
                other.ptr = nullptr;
            }
            return *this;
        }
    };
#endif // OPENCAL_ENABLE_CUDA

} // namespace opencal::backend
