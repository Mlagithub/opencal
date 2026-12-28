#pragma once
// ============================================================================
//  local_domain.hpp — Per-rank aggregation layer for multiple blocks
// ============================================================================
//
//  LocalDomain bundles all blocks owned by a single MPI rank together with
//  their communication metadata.  In Phase 1 (uniform grid, blocks ≈ ranks)
//  there is typically one block per rank.  When AMR is introduced and a rank
//  may hold many blocks, LocalDomain provides the aggregation point without
//  changing the MpiHaloExchange interface.
//
//  The per_block_assemblies vector holds one SimulationAssembly per block
//  in Phase 1.  A future merged-assembly mode will replace this with a single
//  assembly that iterates over all blocks internally.

#include <OpenCAL/communication/mpi_block_info.hpp>

#include <cstddef>
#include <memory>
#include <vector>

namespace opencal
{

    // Forward declarations
    struct SimulationAssembly;

    namespace pipeline
    {

        struct LocalDomain
        {
            int owner_rank = 0;

            /// Communication metadata for every block owned by this rank.
            std::vector<communication::MpiBlockInfo> blocks;

            // ── Phase 1: one SimulationAssembly per block ──
            std::vector<std::unique_ptr<SimulationAssembly>> per_block_assemblies;

            // ── Future (AMR): merged assembly + single Scheduler ──
            // std::unique_ptr<SimulationAssembly> merged_assembly;
            // std::unique_ptr<Scheduler> scheduler;

            /// Total number of interior (non-ghost) nodes across all blocks.
            core::Index total_inner_nodes() const
            {
                core::Index n = 0;
                for (auto &b : blocks)
                {
                    n += b.block.num_inner_nodes();
                }
                return n;
            }

            /// Total number of (local) grid nodes across all blocks.
            core::Index total_grid_nodes() const
            {
                core::Index n = 0;
                for (auto &b : blocks)
                    n += b.block.total_nodes();
                return n;
            }
        };

    } // namespace pipeline
} // namespace opencal
