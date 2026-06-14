#pragma once
// ============================================================================
//  halo_exchange.hpp — GPU-aware dual-stream halo exchange
// ============================================================================
//
//  Replaces the old empty-shell HaloExchange class.  Orchestrates:
//    1. Pack kernel on compute_stream
//    2. Intra-node: cudaMemcpyPeerAsync on halo_stream
//       Inter-node: D2H → cudaLaunchHostFunc → compi MPI
//    3. Unpack kernel on halo_stream (in end())
//
//  compute_stream runs inner collision while halo_stream handles transfers.

#include <OpenCAL/communication/distributed_topology.hpp>

#ifdef OPENCAL_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#ifdef OPENCAL_ENABLE_MPI
#include <compi/compi.h>
#endif

#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace opencal::communication {

// ============================================================================
//  GpuHaloExchange
// ============================================================================

class GpuHaloExchange {
public:
    GpuHaloExchange() = default;

    /// Initialise with topology + per-GPU device assemblies.
    /// Must be called once during compile().
    void init(const DistributedTopology& topo);

    // ── Hooks for Scheduler::set_halo_exchange ──

    /// Begin halo exchange: pack + initiate transfers.
    /// Called after Phase B1 (boundaries), before Phase B2 (inner collision).
    void begin(int parity);

    /// End halo exchange: wait for transfers + unpack.
    /// Called after Phase B2, before Phase B3 (outer collision).
    void end();

    // ── Stream access ──

#ifdef OPENCAL_ENABLE_CUDA
    cudaStream_t compute_stream() const { return compute_stream_; }
    cudaStream_t halo_stream()   const { return halo_stream_; }
#endif

private:
    DistributedTopology topo_;

#ifdef OPENCAL_ENABLE_CUDA
    cudaStream_t compute_stream_ = nullptr;
    cudaStream_t halo_stream_    = nullptr;
    cudaEvent_t  pack_done_event_ = nullptr;

    // Device-side halo buffers (per GPU, per face)
    struct HaloBuffers {
        core::real_t* d_send_buf = nullptr;
        core::real_t* d_recv_buf = nullptr;
        core::real_t* h_send_buf = nullptr;  // pinned host (for inter-node D2H)
        core::real_t* h_recv_buf = nullptr;
        core::Index    buf_elements = 0;
    };
    std::vector<HaloBuffers> buffers_;  // indexed by [face × gpus]

    // Pending MPI requests (populated by cudaLaunchHostFunc callbacks)
    mutable std::mutex pending_mutex_;
    std::vector<void*> pending_sends_;  // TransportRequest* (opaque, compi)
#endif

    bool initialized_ = false;
};

} // namespace opencal::communication
