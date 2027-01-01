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
        PdfLevelSynchronizer(SimulationAssembly &coarse, SimulationAssembly &fine,
                             int coarse_level = 0);

        /// Restrict fine interface -> coarse interface only.
        void restrict_only();

        /// Prolongate coarse interface -> fine interface only.
        void prolongate_only();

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
        int coarse_level_ = 0;
    };

    // ========================================================================
    //  PdfLevelChainSynchronizer — N-level composed PDF interface exchange.
    //  `levels` lists SimulationAssembly pointers ordered coarse -> fine.
    // ========================================================================
    class PdfLevelChainSynchronizer
    {
      public:
        explicit PdfLevelChainSynchronizer(std::vector<SimulationAssembly *> levels)
            : levels_(std::move(levels))
        {
            ASSERT_ENSURE(levels_.size() >= 2, ConfigValidationFailed, "PdfLevelChainSynchronizer",
                          "an N-level chain needs at least two assemblies");
            for (std::size_t i = 0; i < levels_.size(); ++i)
                ASSERT_ENSURE(levels_[i] != nullptr, ConfigValidationFailed,
                              "PdfLevelChainSynchronizer", "level assembly must not be null");
            pairs_.reserve(levels_.size() - 1);
            for (std::size_t level = 0; level + 1 < levels_.size(); ++level)
                pairs_.push_back(std::make_unique<PdfLevelSynchronizer>(
                    *levels_[level], *levels_[level + 1], static_cast<int>(level)));
        }

        PdfLevelSynchronizer &pair(std::size_t level)
        {
            ASSERT_ENSURE(level < pairs_.size(), InvalidArgument, "PdfLevelChainSynchronizer",
                          "level pair index out of range");
            return *pairs_[level];
        }

        void synchronize()
        {
            for (std::size_t level = pairs_.size(); level-- > 0;)
                pairs_[level]->restrict_only();
            for (std::size_t level = 0; level < pairs_.size(); ++level)
                pairs_[level]->prolongate_only();
        }

        void begin_coarse_step()
        {
            for (auto &pair : pairs_)
                pair->begin_coarse_step();
        }

        void interpolate_fine(int level, int substep, int substeps)
        {
            if (level <= 0 || static_cast<std::size_t>(level) > pairs_.size() || substeps <= 0)
                return;
            pairs_[static_cast<std::size_t>(level - 1)]->interpolate_fine(substep, substeps);
        }

        bool interface_empty() const
        {
            for (const auto &pair : pairs_)
                if (!pair->interface_empty())
                    return false;
            return true;
        }

      private:
        std::vector<SimulationAssembly *> levels_;
        std::vector<std::unique_ptr<PdfLevelSynchronizer>> pairs_;
    };

} // namespace opencal::pipeline
