#pragma once
// ============================================================================
//  interaction_registry.hpp — apply typed inter-distribution couplings
// ============================================================================
//
//  The coupling set is closed and typed (see distribution_spec.hpp), so this
//  layer is a visitor rather than a string-keyed registry.

#include <OpenCAL/pipeline/distribution_spec.hpp>

#include <vector>

namespace opencal {

struct SimulationAssembly;
class ISweepHost;

/// Apply typed couplings.  `sweep_host` is the scheme's phase-sweep assembly
/// surface; couplings register their sweeps through it.
void apply_interactions(SimulationAssembly& sim,
                        ISweepHost& sweep_host,
                        const std::vector<CouplingSpec>& couplings);

} // namespace opencal
