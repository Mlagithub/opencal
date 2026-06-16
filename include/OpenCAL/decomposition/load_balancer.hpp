#pragma once
// ============================================================================
//  load_balancer.hpp — Block-to-rank assignment strategies
// ============================================================================
//
//  ILoadBalancer is the abstract interface.  Three implementations:
//    GreedyBalancer  — sort by weight, assign to lightest rank (simple)
//    MortonBalancer  — Morton Z-order sort → contiguous slicing (spatial)
//    MetisBalancer   — graph partitioning via METIS (Phase 4+, heavy AMR)
//
//  All balancers receive a const BlockForest reference and an optional
//  FlagField pointer for fluid-node weighting.  They return a
//  rank → block_ids mapping.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_forest.hpp>
#include <OpenCAL/domain/flag_field.hpp>

#include <cstddef>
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

// ============================================================================
//  GreedyBalancer
// ============================================================================
//
//  Sort blocks by fluid-node count descending, then repeatedly assign the
//  heaviest remaining block to the currently lightest rank.
//  Simple and fast, but completely ignores spatial locality.

class GreedyBalancer : public ILoadBalancer {
public:
    std::vector<std::vector<core::Index>> assign(
        const domain::BlockForest& forest,
        int mpi_size,
        const domain::FlagField* flag_field = nullptr) const override;
};

// ============================================================================
//  MortonBalancer
// ============================================================================
//
//  Encode each block's global offset as a Morton (Z-order) key, sort by key,
//  then slice the sorted list into mpi_size contiguous chunks of roughly
//  equal total fluid-node weight.
//
//  Morton ordering guarantees spatial locality: blocks that are close in 3D
//  space stay close in the 1D sorted list, so each rank gets a spatially
//  contiguous cluster of blocks → minimal inter-rank surface area.

class MortonBalancer : public ILoadBalancer {
public:
    std::vector<std::vector<core::Index>> assign(
        const domain::BlockForest& forest,
        int mpi_size,
        const domain::FlagField* flag_field = nullptr) const override;
};

// ============================================================================
//  MetisBalancer  (stub — Phase 4+)
// ============================================================================
//
//  Models the assignment as a graph-partitioning problem:
//    vertices = blocks       (weight = fluid-node count)
//    edges    = adjacencies  (weight = communication volume estimate)
//  Calls METIS_PartGraphKway to minimise edge-cut (total inter-rank comm).
//
//  Requires libmetis at link time.  Builds the CSR graph from BlockForest
//  adjacency and accounts for resolution-ratio and interconnect topology
//  when computing edge weights.

class MetisBalancer : public ILoadBalancer {
public:
    std::vector<std::vector<core::Index>> assign(
        const domain::BlockForest& forest,
        int mpi_size,
        const domain::FlagField* flag_field = nullptr) const override;
};

} // namespace opencal::decomposition
