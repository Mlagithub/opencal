#pragma once
// ============================================================================
//  cuda_device_buffer.hpp — RAII wrapper for cudaMalloc / cudaFree
// ============================================================================
//
//  Replaces raw cudaMalloc/cudaFree pairs and shared_ptr<void> with custom
//  deleter patterns in the GPU compilation path.  Provides move-only
//  ownership with automatic cleanup.
//
//  Usage:
//    CudaDeviceBuffer buf(n_bytes);
//    buf.upload(host_data, n_bytes);
//    some_kernel<<<...>>>(buf.get(), ...);
//    buf.download(host_data, n_bytes);

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/types.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

namespace opencal::backend
{

    class CudaDeviceBuffer
    {
      public:
        CudaDeviceBuffer() = default;

        /// Allocate `bytes` of device memory on the current CUDA device.
        explicit CudaDeviceBuffer(std::size_t bytes)
        {
            if (bytes > 0)
                cudaMalloc(&ptr_, bytes);
        }

        /// Allocate and immediately upload host data.
        CudaDeviceBuffer(const void *host_data, std::size_t bytes) : CudaDeviceBuffer(bytes)
        {
            upload(host_data, bytes);
        }

        ~CudaDeviceBuffer()
        {
            if (ptr_)
                cudaFree(ptr_);
        }

        // Move-only
        CudaDeviceBuffer(CudaDeviceBuffer &&other) noexcept
            : ptr_(std::exchange(other.ptr_, nullptr))
        {
        }

        CudaDeviceBuffer &operator=(CudaDeviceBuffer &&other) noexcept
        {
            if (this != &other)
            {
                if (ptr_)
                    cudaFree(ptr_);
                ptr_ = std::exchange(other.ptr_, nullptr);
            }
            return *this;
        }

        // No copy
        CudaDeviceBuffer(const CudaDeviceBuffer &) = delete;
        CudaDeviceBuffer &operator=(const CudaDeviceBuffer &) = delete;

        // ── Operations ─────────────────────────────────────────────────────

        void upload(const void *src, std::size_t bytes)
        {
            if (ptr_ && src && bytes > 0)
                cudaMemcpy(ptr_, src, bytes, cudaMemcpyHostToDevice);
        }

        void download(void *dst, std::size_t bytes) const
        {
            if (ptr_ && dst && bytes > 0)
                cudaMemcpy(dst, ptr_, bytes, cudaMemcpyDeviceToHost);
        }

        void memset_async(int value, std::size_t bytes, cudaStream_t stream)
        {
            if (ptr_ && bytes > 0)
                cudaMemsetAsync(ptr_, value, bytes, stream);
        }

        // ── Accessors ──────────────────────────────────────────────────────

        void *get() noexcept
        {
            return ptr_;
        }
        const void *get() const noexcept
        {
            return ptr_;
        }
        explicit operator bool() const noexcept
        {
            return ptr_ != nullptr;
        }

        /// Release ownership of the device pointer.  Caller is responsible
        /// for calling cudaFree.
        [[nodiscard]] void *release() noexcept
        {
            return std::exchange(ptr_, nullptr);
        }

      private:
        void *ptr_ = nullptr;
    };

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
