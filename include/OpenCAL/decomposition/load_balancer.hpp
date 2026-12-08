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
//    metis_balancer.hpp   — graph partitioning via METIS (Phase 4+)
//
//  All balancers receive a const BlockForest reference and an optional
//  FlagField pointer for fluid-node weighting.  They return a
//  rank -> block_ids mapping.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_forest.hpp>
#include <OpenCAL/domain/flag_field.hpp>

#include <vector>

namespace opencal::decomposition {

// ============================================================================
//  ILoadBalancer
// ============================================================================

class ILoadBalancer {
public:
    virtual ~ILoadBalancer() = default;

    /// Assign blocks to MPI ranks.
    /// @param forest      BlockForest with all blocks and adjacency.
    /// @param mpi_size    Total number of MPI ranks.
    /// @param flag_field  Optional per-node flags (nullptr → count every node).
    /// @return rank_to_blocks[rank] = { block_id, ... }
    virtual std::vector<std::vector<core::Index>> assign(
        const domain::BlockForest& forest,
        int mpi_size,
        const domain::FlagField* flag_field = nullptr) const = 0;
};

} // namespace opencal::decomposition
