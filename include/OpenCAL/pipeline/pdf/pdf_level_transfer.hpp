#pragma once
// ============================================================================
//  pdf_level_transfer.hpp — two-level conservative PDF interface synchronizer
// ============================================================================
//
//  Exchanges coarse/fine interface states using local point-to-point (P2P)
//  asynchronous MPI via IHaloTransport (no global MPI_Allreduce).  Both
//  macroscopic moments (rho, rho*u) and non-equilibrium populations f_q^{neq}
//  are transferred and rescaled by tau_c/tau_f (restriction) or tau_f/tau_c
//  (prolongation) to preserve viscous stress continuity across the interface.

#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace opencal::pipeline
{

    class PdfLevelSynchronizer
    {
      public:
        PdfLevelSynchronizer(SimulationAssembly &coarse, SimulationAssembly &fine);

        /// Restrict the fine interface into coarse interface cells and
        /// prolongate the coarse state back into the fine interface cells.
        void synchronize();

        /// Snapshot the coarse stencil cells before the coarse level advances.
        void begin_coarse_step();

        /// Prolongate the linearly interpolated coarse state at the given fine
        /// substep boundary (alpha = substep / substeps).
        void interpolate_fine(int substep, int substeps);

        bool interface_empty() const
        {
            return interface_empty_;
        }
        std::size_t interface_entry_count() const
        {
            return interface_entry_count_;
        }

      private:
        struct CoordKey
        {
            int x = 0;
            int y = 0;
            int z = 0;
            bool operator==(const CoordKey &other) const noexcept
            {
                return x == other.x && y == other.y && z == other.z;
            }
        };

        struct CoordHash
        {
            std::size_t operator()(const CoordKey &key) const noexcept
            {
                std::size_t seed = static_cast<std::size_t>(key.x);
                seed = seed * 1000003u + static_cast<std::size_t>(key.y);
                seed = seed * 1000003u + static_cast<std::size_t>(key.z);
                return seed;
            }
        };

        struct CellRef
        {
            int owner_rank = -1;
            std::size_t local_index = 0;
            core::Index node = 0;
        };

        struct GlobalBlock
        {
            int level = 0;
            int owner_rank = 0;
            std::size_t local_index = 0;
            core::Index block_id = 0;
            domain::BlockDomain domain;
            std::vector<std::uint8_t> solid;
        };

        struct RestrictTarget
        {
            CoordKey coarse_coord{};
            CellRef coarse_ref{};
            std::vector<CellRef> children;
        };

        struct ProlongTerm
        {
            std::size_t source_index = 0;
            core::real_t weight = 0;
        };

        struct ProlongTarget
        {
            CellRef fine_ref{};
            std::vector<ProlongTerm> terms;
        };

        struct RestrictSendItem
        {
            std::size_t target_index = 0;
            CellRef child{};
        };

        struct RestrictSendMsg
        {
            int dest_rank = 0;
            int tag = 0;
            std::vector<RestrictSendItem> items;
            std::vector<core::real_t> buffer;
        };

        struct RestrictRecvMsg
        {
            int src_rank = 0;
            int tag = 0;
            std::vector<std::size_t> target_indices;
            std::vector<core::real_t> buffer;
        };

        struct ProlongSendMsg
        {
            int dest_rank = 0;
            int tag = 0;
            std::vector<std::size_t> source_indices;
            std::vector<core::real_t> buffer;
        };

        struct ProlongRecvMsg
        {
            int src_rank = 0;
            int tag = 0;
            std::vector<std::size_t> source_indices;
            std::vector<core::real_t> buffer;
        };

        void build_layout();
        void build_p2p_plans();
        std::vector<char> serialize_local_meta() const;
        std::vector<GlobalBlock> parse_frames(const std::vector<char> &gathered) const;

        int current_rank() const;
        int components() const
        {
            return 1 + dim_ + q_;
        }
        core::real_t tau_of(const SimulationAssembly &assembly) const;
        void gather_coarse_sources(std::vector<core::real_t> &values);
        void restore_coarse_interface(const std::vector<core::real_t> &restricted);
        void prolongate_fine(const std::vector<core::real_t> &coarse_values);
        void write_state(SimulationAssembly &assembly, const CellRef &ref,
                         const core::real_t *values, core::real_t neq_scale, int parity) const;
        void read_state(const SimulationAssembly &assembly, const CellRef &ref, int parity,
                        core::real_t *out) const;

        SimulationAssembly *coarse_;
        SimulationAssembly *fine_;
        int dim_ = 2;
        int q_ = 0;
        core::real_t tau_coarse_ = core::real_t(1);
        core::real_t tau_fine_ = core::real_t(1);
        bool periodic_[3] = {false, false, false};
        int coarse_dims_[3] = {0, 0, 0};
        int fine_dims_[3] = {0, 0, 0};
        std::vector<GlobalBlock> coarse_blocks_;
        std::vector<GlobalBlock> fine_blocks_;
        std::vector<RestrictTarget> restrict_targets_;
        std::vector<CellRef> coarse_sources_;
        std::vector<ProlongTarget> prolong_targets_;
        std::vector<RestrictSendMsg> restrict_sends_;
        std::vector<RestrictRecvMsg> restrict_recvs_;
        std::vector<ProlongSendMsg> prolong_sends_;
        std::vector<ProlongRecvMsg> prolong_recvs_;
        std::unique_ptr<communication::IHaloTransport> transport_;
        std::vector<core::real_t> coarse_snapshot_;
        std::vector<core::real_t> coarse_current_;
        std::vector<core::real_t> coarse_blended_;
        std::vector<core::real_t> restrict_values_;
        bool snapshot_valid_ = false;
        bool interface_empty_ = true;
        std::size_t interface_entry_count_ = 0;
    };

} // namespace opencal::pipeline
