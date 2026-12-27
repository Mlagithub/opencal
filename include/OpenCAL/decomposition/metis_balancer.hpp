#pragma once
// ============================================================================
//  metis_balancer.hpp — weighted dual-graph block-to-rank assignment
// ============================================================================
//
//  Vertices are blocks, vertex weights are per-block work estimates, and edge
//  weights count the shared face, edge, or corner nodes between two adjacent
//  blocks.  With OPENCAL_USE_METIS the weighted graph is partitioned by
//  METIS_PartGraphKway using a fixed seed; otherwise a deterministic
//  graph-aware greedy assignment is used.  Rank labels and per-rank block
//  order are canonicalised by global block id so repeated calls with the same
//  input return identical assignments.

#include <OpenCAL/decomposition/load_balancer.hpp>

#include <cstddef>

namespace opencal::decomposition
{

    struct PartitionQuality
    {
        bool used_metis = false;
        std::size_t block_count = 0;
        int rank_count = 0;
        core::Index total_weight = 0;
        core::Index min_rank_weight = 0;
        core::Index max_rank_weight = 0;
        std::size_t min_rank_block_count = 0;
        std::size_t max_rank_block_count = 0;
        double weight_imbalance = 0.0;
        core::Index cut_edge_count = 0;
        core::Index cut_edge_weight = 0;
    };

    class MetisBalancer : public ILoadBalancer
    {
      public:
        std::vector<std::vector<core::Index>> assign(const domain::BlockForest &forest,
                                                     int mpi_size,
                                                     const BlockWeights &weights) const override;

        // Deterministic graph-aware greedy assignment used when METIS is not
        // compiled in; public so its cut weight can be compared in a METIS build.
        std::vector<std::vector<core::Index>> assign_heuristic(const domain::BlockForest &forest,
                                                               int mpi_size,
                                                               const BlockWeights &weights) const;

        PartitionQuality measure_quality(
            const domain::BlockForest &forest,
            const std::vector<std::vector<core::Index>> &rank_to_blocks,
            const BlockWeights &weights) const;

        static constexpr bool metis_compiled() noexcept
        {
#ifdef OPENCAL_USE_METIS
            return true;
#else
            return false;
#endif
        }
    };

} // namespace opencal::decomposition
