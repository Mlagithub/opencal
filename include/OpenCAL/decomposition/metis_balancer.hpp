#pragma once
// ============================================================================
//  metis_balancer.hpp — graph-partitioning balancer (stub, Phase 4+)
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

#include <OpenCAL/decomposition/load_balancer.hpp>

namespace opencal::decomposition {

class MetisBalancer : public ILoadBalancer {
public:
    std::vector<std::vector<core::Index>> assign(
        const domain::BlockForest& forest,
        int mpi_size,
        const domain::FlagField* flag_field = nullptr) const override;
};

} // namespace opencal::decomposition
