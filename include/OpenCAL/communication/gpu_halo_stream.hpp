#pragma once
// ============================================================================
//  gpu_halo_stream.hpp — dedicated CUDA stream and events for halo exchange
// ============================================================================
//
//  Halo packing reads state produced by the compute stream and unpacking writes
//  ghost layers that the compute stream reads later.  Running both on the
//  compute stream forces host-visible synchronization of the whole stream;
//  a separate stream lets halo work wait only for the state it consumes and
//  lets the compute stream wait only for the ghost layers it needs.
//
//  Two events express the dependency edges explicitly:
//    compute_done: recorded on the compute stream before packing; the halo
//                  stream waits for it so packing observes completed compute.
//    halo_done:    recorded on the halo stream after unpacking; the compute
//                  stream waits for it before consuming ghost values.

#ifdef OPENCAL_ENABLE_CUDA

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace opencal::communication
{

    class GpuHaloStream
    {
      public:
        GpuHaloStream() = default;

        ~GpuHaloStream()
        {
            release();
        }

        GpuHaloStream(const GpuHaloStream &) = delete;
        GpuHaloStream &operator=(const GpuHaloStream &) = delete;

        GpuHaloStream(GpuHaloStream &&other) noexcept
        {
            swap(other);
        }

        GpuHaloStream &operator=(GpuHaloStream &&other) noexcept
        {
            if (this != &other)
            {
                release();
                swap(other);
            }
            return *this;
        }

        /// Callers serialize access to one instance: both events are reused
        /// across steps, which is safe only while a single host thread drives
        /// the exchange.
        void create(int device_id)
        {
            release();
            device_id_ = device_id;
            check(cudaSetDevice(device_id_), "cudaSetDevice");
            cudaError_t status = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
            if (status != cudaSuccess)
                throw_error(status, "cudaStreamCreateWithFlags");
            status = cudaEventCreateWithFlags(&compute_done_, cudaEventDisableTiming);
            if (status != cudaSuccess)
            {
                cudaStreamDestroy(stream_);
                stream_ = nullptr;
                throw_error(status, "cudaEventCreate compute_done");
            }
            status = cudaEventCreateWithFlags(&halo_done_, cudaEventDisableTiming);
            if (status != cudaSuccess)
            {
                cudaEventDestroy(compute_done_);
                cudaStreamDestroy(stream_);
                compute_done_ = nullptr;
                stream_ = nullptr;
                throw_error(status, "cudaEventCreate halo_done");
            }
            valid_ = true;
        }

        void release() noexcept
        {
            if (!valid_ && stream_ == nullptr && compute_done_ == nullptr && halo_done_ == nullptr)
                return;
            // Best-effort cleanup: destructors cannot report a device-selection
            // error and the handles still have to be released.
            (void)cudaSetDevice(device_id_);
            if (compute_done_ != nullptr)
                cudaEventDestroy(compute_done_);
            if (halo_done_ != nullptr)
                cudaEventDestroy(halo_done_);
            if (stream_ != nullptr)
                cudaStreamDestroy(stream_);
            stream_ = nullptr;
            compute_done_ = nullptr;
            halo_done_ = nullptr;
            valid_ = false;
        }

        bool valid() const
        {
            return valid_;
        }
        int device_id() const
        {
            return device_id_;
        }
        cudaStream_t stream() const
        {
            return stream_;
        }

        /// Marks the point on the compute stream whose writes halo packing reads.
        void record_compute_done(cudaStream_t compute_stream)
        {
            check(cudaEventRecord(compute_done_, compute_stream), "record compute_done");
        }

        /// Orders subsequent halo-stream work after the recorded compute point.
        void halo_wait_compute()
        {
            check(cudaStreamWaitEvent(stream_, compute_done_, 0), "halo wait compute_done");
        }

        /// Marks the point on the halo stream whose ghost writes compute reads.
        void record_halo_done()
        {
            check(cudaEventRecord(halo_done_, stream_), "record halo_done");
        }

        /// Orders subsequent compute-stream work after the recorded halo point.
        void compute_wait_halo(cudaStream_t compute_stream)
        {
            check(cudaStreamWaitEvent(compute_stream, halo_done_, 0), "compute wait halo_done");
        }

        /// Host-side wait for all queued halo-stream work.
        void synchronize()
        {
            check(cudaStreamSynchronize(stream_), "halo stream synchronize");
        }

      private:
        static void throw_error(cudaError_t status, const char *what)
        {
            throw std::runtime_error(std::string("gpu halo stream: ") + what + ": " +
                                     cudaGetErrorString(status));
        }

        static void check(cudaError_t status, const char *what)
        {
            if (status != cudaSuccess)
                throw_error(status, what);
        }

        void swap(GpuHaloStream &other) noexcept
        {
            std::swap(device_id_, other.device_id_);
            std::swap(stream_, other.stream_);
            std::swap(compute_done_, other.compute_done_);
            std::swap(halo_done_, other.halo_done_);
            std::swap(valid_, other.valid_);
        }

        int device_id_ = 0;
        cudaStream_t stream_ = nullptr;
        cudaEvent_t compute_done_ = nullptr;
        cudaEvent_t halo_done_ = nullptr;
        bool valid_ = false;
    };

} // namespace opencal::communication

#endif // OPENCAL_ENABLE_CUDA
