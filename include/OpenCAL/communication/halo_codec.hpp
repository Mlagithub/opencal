#pragma once
// ============================================================================
//  halo_codec.hpp — representation-agnostic halo payload serialiser
// ============================================================================
//
//  A codec binds one state object (a PDF distribution, a moment block, or a
//  device-resident counterpart) to the halo exchange engine.  The engine only
//  knows how many values each node contributes and how to serialise or scatter
//  a node list; it never needs to know which representation owns those values.

#include <OpenCAL/core/types.hpp>

#include <cstddef>
#include <stdexcept>

namespace opencal::communication
{

    class IHaloCodec
    {
      public:
        virtual ~IHaloCodec() = default;

        /// Elements per halo node.  Buffers are sliced as payload_size()
        /// contiguous runs of nodes.size().
        virtual core::Index payload_size() const = 0;

        /// Serialise `nodes` from the bound state into `out`.
        virtual void pack(core::span<const core::Index> nodes, core::real_t *out,
                          int parity) const = 0;

        /// Scatter `in` into `nodes` of the bound state.
        virtual void unpack(core::span<const core::Index> nodes, const core::real_t *in,
                            int parity) = 0;

        /// True when the codec can read and write device buffers directly.  The
        /// exchange keeps the host staging path whenever this is false.
        virtual bool supports_device_buffers() const
        {
            return false;
        }

        /// Allocate a device buffer owned by the codec's device.  Returning null
        /// tells the exchange to keep the host staging path.
        virtual void *allocate_device_buffer(std::size_t /*bytes*/) const
        {
            return nullptr;
        }

        /// Release a buffer obtained from allocate_device_buffer().
        virtual void free_device_buffer(void *buffer) const
        {
            if (buffer != nullptr)
                throw std::logic_error("IHaloCodec: device buffers are not supported");
        }

        /// Queue a host-to-device copy on the codec's halo stream.
        virtual void upload_device_bytes(void * /*device_destination*/,
                                         const void * /*host_source*/, std::size_t /*bytes*/) const
        {
            throw std::logic_error("IHaloCodec: device buffers are not supported");
        }

        /// Queue a device-to-host copy on the codec's halo stream.  The caller
        /// waits for the stream before reading the host buffer.
        virtual void download_device_bytes(void * /*host_destination*/,
                                           const void * /*device_source*/,
                                           std::size_t /*bytes*/) const
        {
            throw std::logic_error("IHaloCodec: device buffers are not supported");
        }

        /// Block until all queued halo-stream work on the codec's device completes.
        virtual void synchronize_device() const
        {
            throw std::logic_error("IHaloCodec: device buffers are not supported");
        }

        /// Serialise face nodes directly into device memory (payload only).
        virtual void pack_device(core::span<const core::Index> /*nodes*/,
                                 core::real_t * /*device_out*/, int /*parity*/) const
        {
            throw std::logic_error("IHaloCodec: device buffers are not supported");
        }

        /// Scatter payload read directly from device memory into ghost nodes.
        virtual void unpack_device(core::span<const core::Index> /*nodes*/,
                                   const core::real_t * /*device_in*/, int /*parity*/)
        {
            throw std::logic_error("IHaloCodec: device buffers are not supported");
        }

        /// Copy a same-rank neighbour patch directly on device without staging
        /// through host memory. Returns true when handled on device.
        virtual bool copy_to_peer_device(core::span<const core::Index> /*source_nodes*/,
                                         core::span<const core::Index> /*destination_nodes*/,
                                         IHaloCodec & /*destination_codec*/, int /*parity*/) const
        {
            return false;
        }
    };

} // namespace opencal::communication
