#pragma once
// ============================================================================
//  halo_transport.hpp — Communication backend abstraction
// ============================================================================
//
//  IHaloTransport decouples MpiHaloExchange from the concrete communication
//  mechanism.  Implementations:
//    MpiTransport           — MPI_Isend / MPI_Irecv (cross-node, via compi)
//    IntraRankTransport     — direct memcpy (same rank, multiple blocks)
//    IntraNodeTransport     — MPI-3 shared memory (same node, deferred Phase 3+)

#include <OpenCAL/core/types.hpp>

#include <cstddef>
#include <memory>
#include <vector>

namespace opencal::communication {

// ============================================================================
//  IHaloTransport
// ============================================================================

class IHaloTransport {
public:
    virtual ~IHaloTransport() = default;

    /// Begin an asynchronous send.  `tag` is an opaque identifier the caller
    /// uses to match send/recv pairs.
    virtual void isend(int target_rank, const void* buf, std::size_t bytes,
                       int tag) = 0;

    /// Begin an asynchronous receive.
    virtual void irecv(int source_rank, void* buf, std::size_t bytes,
                       int tag) = 0;

    /// Block until all outstanding sends and receives complete.
    virtual void wait_all() = 0;

    /// Maximum number of in-flight requests this transport can handle.
    virtual int max_inflight() const { return 64; }
};

// ============================================================================
//  IntraRankTransport — direct memcpy for blocks on the same MPI rank
// ============================================================================
//
//  When multiple blocks are co-located on one rank (Phase 3+ AMR), halo data
//  between them lives in the same virtual address space.  Instead of going
//  through MPI, we record {src, dst, bytes} tuples and memcpy in wait_all().
//
//  This transport works with or without MPI — it only depends on the blocks
//  sharing a process address space.

class IntraRankTransport final : public IHaloTransport {
public:
    IntraRankTransport() = default;

    void isend(int target_rank, const void* buf, std::size_t bytes,
               int tag) override;
    void irecv(int source_rank, void* buf, std::size_t bytes,
               int tag) override;
    void wait_all() override;
    int  max_inflight() const override { return 256; }

private:
    struct Transfer {
        const void* src;
        void*       dst;
        std::size_t bytes;
    };
    std::vector<Transfer> xfers_;
};

// ============================================================================
//  IntraNodeTransport — MPI-3 shared memory (stub, Phase 3+)
// ============================================================================
//
//  For blocks on different ranks but the same physical node, MPI-3 RMA
//  (MPI_Win_allocate_shared) allows zero-copy access to the neighbour's
//  ghost layer.  This stub throws with a clear message so that early
//  adopters know it is not yet wired.

class IntraNodeTransport final : public IHaloTransport {
public:
    IntraNodeTransport() = default;

    void isend(int target_rank, const void* buf, std::size_t bytes,
               int tag) override;
    void irecv(int source_rank, void* buf, std::size_t bytes,
               int tag) override;
    void wait_all() override;
};

// ============================================================================
//  Transport factory
// ============================================================================

/// Create the appropriate transport for the given set of blocks.
/// Currently returns MpiTransport by default;
/// IntraRankTransport when all halos are same-rank.
std::unique_ptr<IHaloTransport> create_transport(
    const std::vector<struct MpiBlockInfo>& blocks);

} // namespace opencal::communication
