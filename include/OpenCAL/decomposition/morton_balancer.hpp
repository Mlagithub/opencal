#pragma once
// ============================================================================
//  morton_balancer.hpp — spatially local block-to-rank slicing
// ============================================================================
//
//  Encode each block's global offset as a Morton (Z-order) key, sort by key,
//  then slice the sorted list into mpi_size contiguous chunks of roughly
//  equal total fluid-node weight.
//
//  Morton ordering guarantees spatial locality: blocks that are close in 3D
//  space stay close in the 1D sorted list, so each rank gets a spatially
//  contiguous cluster of blocks -> minimal inter-rank surface area.

#include <OpenCAL/decomposition/load_balancer.hpp>

namespace opencal::decomposition
{

    class MortonBalancer : public ILoadBalancer
    {
      public:
        std::vector<std::vector<core::Index>> assign(const domain::BlockForest &forest,
                                                     int mpi_size,
                                                     const BlockWeights &weights) const override;
    };

} // namespace opencal::decomposition
