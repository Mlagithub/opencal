#pragma once
// ============================================================================
//  mpi_halo_exchange.hpp — PDF halo exchange adapter
// ============================================================================
//
//  The PDF representation only chooses which payload each distribution
//  exchanges by building a codec per distribution.  Planning, tags, wire
//  headers, transfers and same-rank copies all live in the shared engine.

#include <OpenCAL/communication/block_halo_engine.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/pipeline/local_domain.hpp>
#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>

#include <cstddef>
#include <memory>

namespace opencal::pipeline::pdf
{
    class MpiHaloExchange
    {
      public:
        MpiHaloExchange() = default;
        ~MpiHaloExchange() = default;

        MpiHaloExchange(const MpiHaloExchange &) = delete;
        MpiHaloExchange &operator=(const MpiHaloExchange &) = delete;

        /// Initialise with topology, transport, and payload selection.
        /// @param domain        LocalDomain with all blocks owned by this rank.
        /// @param sim           SimulationAssembly (access to distributions).
        /// @param transport     Communication backend.
        /// @param pack_strategy Cold-path selection of the exchanged payload; one
        ///                      codec is built per distribution here.
        void init(LocalDomain domain, SimulationAssembly &sim,
                  std::unique_ptr<communication::IHaloTransport> transport,
                  std::unique_ptr<IHaloPackStrategy> pack_strategy);

        /// Begin halo exchange: pack + initiate async transfers.
        void begin(int parity);

        /// End halo exchange: wait for transfers + unpack into ghost layers.
        void end();

        /// True when cross-rank messages are transferred directly between
        /// device buffers instead of host staging buffers.
        bool uses_device_transfer() const;

        std::size_t message_count() const;
        std::size_t message_bytes() const;
        std::size_t local_copy_count() const;
        std::size_t deduplicated_directions() const;

      private:
        communication::BlockHaloEngine engine_;
        bool initialized_ = false;
    };

} // namespace opencal::pipeline::pdf
