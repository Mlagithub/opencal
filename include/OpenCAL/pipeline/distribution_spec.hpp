#pragma once
// ============================================================================
//  distribution_spec.hpp — CouplingSpec declaration type
// ============================================================================

#include <configweave/config.h>

#include <string>
#include <vector>

namespace opencal {

// ============================================================================
//  CouplingSpec — model's declaration of one inter-distribution coupling
// ============================================================================

struct CouplingSpec {
    std::string type;
    std::vector<int> sources;
    std::vector<int> targets;
    cfg::View config{nullptr};  // sub-view with coupling-specific params
};

} // namespace opencal
