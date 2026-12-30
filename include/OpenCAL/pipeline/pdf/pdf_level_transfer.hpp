#pragma once
// ============================================================================
//  pdf_level_transfer.hpp — static two-level macro interface synchronizer for
//  the PDF representation
// ============================================================================
//
//  The coarse and fine PDF schemes advance independently between coarse sync
//  points.  This synchronizer exchanges only the coarse/fine interface:
//  restriction averages the fine children of interface coarse cells into the
//  coarse cell, and prolongation reconstructs fine interface cells (including
//  the fine ghost layer next to a coarse-only cell) from the coarse stencil.
//  Interface nodes get fresh equilibrium populations from their transferred
//  macroscopic state, keeping the single-buffer layout consistent at the sync
//  point.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <cstddef>
#include <cstdint>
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

        void build_layout();
        std::vector<char> serialize_local_meta() const;
        std::vector<GlobalBlock> parse_frames(const std::vector<char> &gathered) const;

        int current_rank() const;
        int components() const
        {
            return 1 + dim_;
        }
        void gather_coarse_sources(std::vector<core::real_t> &values) const;
        void restore_coarse_interface(const std::vector<core::real_t> &restricted);
        void prolongate_fine(const std::vector<core::real_t> &coarse_values);
        void write_macro_and_equilibrium(SimulationAssembly &assembly, const CellRef &ref,
                                         const core::real_t *values, int parity) const;
        void read_macro(const SimulationAssembly &assembly, const CellRef &ref,
                        core::real_t *out) const;

        SimulationAssembly *coarse_;
        SimulationAssembly *fine_;
        int dim_ = 2;
        bool periodic_[3] = {false, false, false};
        int coarse_dims_[3] = {0, 0, 0};
        int fine_dims_[3] = {0, 0, 0};
        std::vector<GlobalBlock> coarse_blocks_;
        std::vector<GlobalBlock> fine_blocks_;
        std::vector<RestrictTarget> restrict_targets_;
        std::vector<CellRef> coarse_sources_;
        std::vector<ProlongTarget> prolong_targets_;
        std::vector<core::real_t> coarse_snapshot_;
        std::vector<core::real_t> coarse_current_;
        std::vector<core::real_t> coarse_blended_;
        std::vector<core::real_t> restrict_values_;
        bool snapshot_valid_ = false;
        bool interface_empty_ = true;
        std::size_t interface_entry_count_ = 0;
    };

} // namespace opencal::pipeline
