#pragma once
// ============================================================================
//  IDeviceHaloBuffers.hpp — device halo buffer transfer capability
// ============================================================================
//
//  Shared by the per-block device engine and the scheme-level device halo
//  accessor so both expose the same buffer operations.  Unsupported methods
//  fail loudly instead of silently doing nothing: callers must check
//  supports_device_buffers() before selecting the device path.

#include <cstddef>
#include <stdexcept>

namespace opencal::core
{

    class IDeviceHaloBuffers
    {
      public:
        virtual ~IDeviceHaloBuffers() = default;

        /// True when the implementation can exchange payloads directly in device
        /// memory without a host staging buffer.
        virtual bool supports_device_buffers() const
        {
            return false;
        }

        /// Allocate a device transfer buffer; null tells the caller to keep the
        /// host staging path.
        virtual void *allocate_device_buffer(std::size_t /*bytes*/)
        {
            return nullptr;
        }

        virtual void free_device_buffer(void *buffer)
        {
            if (buffer != nullptr)
                throw std::logic_error("IDeviceHaloBuffers: device buffers are not supported");
        }

        /// Queue a host-to-device byte copy on the halo stream.
        virtual void upload_device_bytes(void * /*device_destination*/,
                                         const void * /*host_source*/, std::size_t /*bytes*/)
        {
            throw std::logic_error("IDeviceHaloBuffers: device buffers are not supported");
        }

        /// Queue a device-to-host byte copy on the halo stream; the caller waits
        /// for the stream before reading the host buffer.
        virtual void download_device_bytes(void * /*host_destination*/,
                                           const void * /*device_source*/, std::size_t /*bytes*/)
        {
            throw std::logic_error("IDeviceHaloBuffers: device buffers are not supported");
        }

        /// Wait for all halo-stream work owned by this implementation.
        virtual void synchronize_halo_streams()
        {
            throw std::logic_error("IDeviceHaloBuffers: device buffers are not supported");
        }
    };

} // namespace opencal::core
