#pragma once
// ============================================================================
//  greedy_balancer.hpp — assign each block to the currently lightest rank
// ============================================================================
//
//  Sort blocks by fluid-node count descending, then repeatedly assign the
//  heaviest remaining block to the currently lightest rank.
//  Simple and fast, but completely ignores spatial locality.

#include <OpenCAL/decomposition/load_balancer.hpp>

namespace opencal::decomposition
{

    class GreedyBalancer : public ILoadBalancer
    {
      public:
        std::vector<std::vector<core::Index>> assign(const domain::BlockForest &forest,
                                                     int mpi_size,
                                                     const BlockWeights &weights) const override;
    };

} // namespace opencal::decomposition
