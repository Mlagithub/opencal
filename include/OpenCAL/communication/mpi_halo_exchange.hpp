#pragma once
// ============================================================================
//  mpi_halo_exchange.hpp — CPU halo exchange for multi-block MPI
// ============================================================================

#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/communication/halo_pack_cpu.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/pipeline/local_domain.hpp>

#include <memory>
#include <vector>

namespace opencal::communication {

// ============================================================================
//  MpiHaloExchange
// ============================================================================

class MpiHaloExchange {
public:
    MpiHaloExchange() = default;

    /// Initialise with topology, transport, and payload selection.
    /// @param domain        LocalDomain with all blocks owned by this rank.
    /// @param sim           SimulationAssembly (access to distributions).
    /// @param transport     Communication backend.
    /// @param pack_strategy Cold-path selection of the exchanged payload; one
    ///                      codec is built per distribution here.
    void init(pipeline::LocalDomain domain,
              struct SimulationAssembly& sim,
              std::unique_ptr<IHaloTransport> transport,
              std::unique_ptr<IHaloPackStrategy> pack_strategy);

    // ── Scheduler callbacks ──────────────────────────────────────────────

    /// Begin halo exchange: pack + initiate async transfers.
    /// Called after Phase B1 (boundaries), before Phase B2 (inner collision).
    void begin(int parity);

    /// End halo exchange: wait for transfers + unpack into ghost layers.
    /// Called after Phase B2, before Phase B3 (outer collision).
    void end();

private:
    pipeline::LocalDomain domain_;
    SimulationAssembly* sim_ = nullptr;
    std::unique_ptr<IHaloTransport> transport_;
    /// One codec per distribution, built once at init.  The loop no longer
    /// names a representation, so any codec type plugs in here.
    std::vector<std::unique_ptr<IHaloCodec>> codecs_;

    /// A single halo buffer, storing direct pointers back to the per-block
    /// DirectionalHalo it services — no O(N^2) lookup in begin()/end().
    struct HaloBuffer {
        int neighbor_rank;
        int tag;
        int direction;                         // lattice direction index

        // Direct pointers into domain_.blocks[].communication_halos —
        // valid for the lifetime of MpiHaloExchange (domain_ is stable).
        const MpiBlockInfo* block_info  = nullptr;
        const MpiBlockInfo::DirectionalHalo* halo = nullptr;

        std::vector<core::real_t> send_buf;
        std::vector<core::real_t> recv_buf;
    };
    std::vector<HaloBuffer> buffers_;

    int current_parity_ = 0;
    bool initialized_ = false;
};

} // namespace opencal::communication
