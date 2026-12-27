#pragma once
// ============================================================================
//  load_balancer.hpp — Block-to-rank assignment interface
// ============================================================================
//
//  ILoadBalancer is the abstract interface.  Concrete strategies live in
//  their own headers so an implementation can be included without pulling in
//  the others:
//
//    greedy_balancer.hpp  — sort by weight, assign to lightest rank
//    morton_balancer.hpp  — Morton Z-order sort -> contiguous slicing
//    metis_balancer.hpp   — weighted dual-graph partitioning with heuristic fallback
//
//  All balancers receive a const BlockForest reference and a per-block weight
//  vector.  The weights are supplied by the assembly layer, which is the only
//  place that can interpret the field data against the block geometry; the
//  balancers themselves only do assignment arithmetic.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_forest.hpp>

#include <vector>

namespace opencal::decomposition {

// ============================================================================
//  ILoadBalancer
// ============================================================================

/// Per-block work estimate, in `forest.blocks()` order.  An empty vector
/// means every block weighs the same.
using BlockWeights = std::vector<core::Index>;

class ILoadBalancer {
public:
    virtual ~ILoadBalancer() = default;

    /// Assign blocks to MPI ranks.
    /// @param forest      BlockForest with all blocks and adjacency.
    /// @param mpi_size    Total number of MPI ranks.
    /// @param weights     Per-block work estimate (empty → uniform).
    /// @return rank_to_blocks[rank] = { block_id, ... }
    virtual std::vector<std::vector<core::Index>> assign(
        const domain::BlockForest& forest,
        int mpi_size,
        const BlockWeights& weights) const = 0;
};

} // namespace opencal::decomposition
