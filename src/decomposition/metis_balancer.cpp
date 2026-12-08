// ============================================================================
//  metis_balancer.cpp — Graph-partitioning block-to-rank assignment (stub)
// ============================================================================
//
//  Full implementation deferred to Phase 4+ (AMR + ≥200 blocks).  The stub
//  throws a runtime error with a clear message so that early adopters know
//  it is not yet wired.
//
//  When implemented:
//    1. Build CSR adjacency graph from BlockForest (vertices = blocks, edges =
//       neighbour pairs, edge weights = estimated communication volume).
//    2. Call METIS_PartGraphKway with per-vertex fluid-node weights.
//    3. Return rank → block_ids mapping.
//
//  Link-time dependency: libmetis (BSD-licensed, ~2 MB).

#include <OpenCAL/decomposition/metis_balancer.hpp>
#include <OpenCAL/core/registry.hpp>

#include <OpenCAL/core/assert_policy.hpp>
#include <string>

namespace opencal::decomposition {

std::vector<std::vector<core::Index>> MetisBalancer::assign(
    const domain::BlockForest& /*forest*/,
    int /*mpi_size*/,
    const domain::FlagField* /*flag_field*/) const
{
    ASSERT_ENSURE(false, FeatureUnavailable, "MetisBalancer is not yet implemented (Phase 4+). Use MortonBalancer or GreedyBalancer instead.");
    return {};
}

// ============================================================================
//  Component registration (stub — throws at runtime, but registered so
//  core::Registry can surface a clear error message rather than "not found").
// ============================================================================

using LoadBalancerRegistry =
    core::Registry<std::string, std::unique_ptr<ILoadBalancer>>;

static const core::Registrar<LoadBalancerRegistry, MetisBalancer>
    _reg_metis{LoadBalancerRegistry::instance(), "Metis"};

} // namespace opencal::decomposition
