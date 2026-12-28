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

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_forest.hpp>

#include <memory>
#include <string>
#include <vector>

namespace opencal::decomposition
{

    // ============================================================================
    //  ILoadBalancer
    // ============================================================================

    /// Per-block work estimate, in `forest.blocks()` order.  An empty vector
    /// means every block weighs the same.
    using BlockWeights = std::vector<core::Index>;

    class ILoadBalancer
    {
      public:
        virtual ~ILoadBalancer() = default;

        /// Assign blocks to MPI ranks.
        /// @param forest      BlockForest with all blocks and adjacency.
        /// @param mpi_size    Total number of MPI ranks.
        /// @param weights     Per-block work estimate (empty → uniform).
        /// @return rank_to_blocks[rank] = { block_id, ... }
        virtual std::vector<std::vector<core::Index>> assign(const domain::BlockForest &forest,
                                                             int mpi_size,
                                                             const BlockWeights &weights) const = 0;
    };

    /// Canonical registry instance type for the block-to-rank strategies.
    using LoadBalancerRegistry = core::Registry<std::string, std::unique_ptr<ILoadBalancer>>;

    /// Keeps the translation unit that registers every built-in balancer in the
    /// link of an executable.  Each strategy registers itself from its own source
    /// file, and a static initialiser in a library object is dropped unless the
    /// executable references something from that object; an executable that only
    /// looks balancers up by name would otherwise see none of them and fall back
    /// to the default.
    void ensure_builtin_balancers_linked();

} // namespace opencal::decomposition
