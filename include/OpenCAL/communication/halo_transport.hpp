#pragma once
// ============================================================================
//  halo_transport.hpp — Communication backend abstraction
// ============================================================================
//
//  IHaloTransport decouples MpiHaloExchange from the concrete communication
//  mechanism.  Implementations:
//    MpiTransport           — MPI_Isend / MPI_Irecv (cross-node, via compi)
//    IntraRankTransport     — direct memcpy (same rank, multiple blocks)
//    IntraNodeTransport     — MPI-3 shared memory (same node, 未实现桩)

#include <OpenCAL/communication/halo_tag_codec.hpp>
#include <OpenCAL/core/types.hpp>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace opencal::communication
{

    // ============================================================================
    //  IHaloTransport
    // ============================================================================

    class IHaloTransport
    {
      public:
        virtual ~IHaloTransport() = default;

        /// Begin an asynchronous send.  `tag` is an opaque identifier the caller
        /// uses to match send/recv pairs.
        virtual void isend(int target_rank, const void *buf, std::size_t bytes, int tag) = 0;

        /// Begin an asynchronous receive.
        virtual void irecv(int source_rank, void *buf, std::size_t bytes, int tag) = 0;

        /// Block until all outstanding sends and receives complete.
        virtual void wait_all() = 0;

        /// True when this transport can hand device buffers to the communication
        /// backend without copying them through host memory first.
        virtual bool supports_device_buffers() const
        {
            return false;
        }

        /// Begin an asynchronous send from device memory.  Callers check
        /// supports_device_buffers() before selecting this entry point.
        virtual void isend_device(int /*target_rank*/, const void * /*device_buffer*/,
                                  std::size_t /*bytes*/, int /*tag*/)
        {
            throw std::logic_error("IHaloTransport: device buffers are not supported");
        }

        /// Begin an asynchronous receive into device memory.
        virtual void irecv_device(int /*source_rank*/, void * /*device_buffer*/,
                                  std::size_t /*bytes*/, int /*tag*/)
        {
            throw std::logic_error("IHaloTransport: device buffers are not supported");
        }

        /// Largest valid positive message tag reported by this transport.
        virtual int tag_upper_bound() const
        {
            return HaloTagCodec::kDefaultTagUpperBound;
        }
    };

    // ============================================================================
    //  IntraRankTransport — direct memcpy for blocks on the same MPI rank
    // ============================================================================
    //
    //  同 rank 多块共享同一进程地址空间，块间 halo 数据可直接拷贝：记录
    //  {src, dst, bytes} 元组，在 wait_all() 中执行 memcpy，不经过 MPI。
    //
    //  This transport works with or without MPI — it only depends on the blocks
    //  sharing a process address space.

    class IntraRankTransport final : public IHaloTransport
    {
      public:
        IntraRankTransport() = default;

        void isend(int target_rank, const void *buf, std::size_t bytes, int tag) override;
        void irecv(int source_rank, void *buf, std::size_t bytes, int tag) override;
        void wait_all() override;

      private:
        struct Transfer
        {
            const void *src;
            void *dst;
            std::size_t bytes;
        };
        std::vector<Transfer> xfers_;
    };

    // ============================================================================
    //  IntraNodeTransport — MPI-3 shared memory (未实现桩)
    // ============================================================================
    //
    //  For blocks on different ranks but the same physical node, MPI-3 RMA
    //  (MPI_Win_allocate_shared) allows zero-copy access to the neighbour's
    //  ghost layer.  This stub throws with a clear message so that early
    //  adopters know it is not yet wired.

    class IntraNodeTransport final : public IHaloTransport
    {
      public:
        IntraNodeTransport() = default;

        void isend(int target_rank, const void *buf, std::size_t bytes, int tag) override;
        void irecv(int source_rank, void *buf, std::size_t bytes, int tag) override;
        void wait_all() override;
    };

    // ============================================================================
    //  Transport factory
    // ============================================================================

    /// Create the appropriate transport for the given set of blocks.
    /// Currently returns MpiTransport by default;
    /// IntraRankTransport when all halos are same-rank.
    std::unique_ptr<IHaloTransport> create_transport(
        const std::vector<struct MpiBlockInfo> &blocks);

} // namespace opencal::communication
