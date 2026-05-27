#ifndef OPENCAL_CPP_OPENCAL_HPP
#define OPENCAL_CPP_OPENCAL_HPP

// Core Data Structures
#include "discrete/core/types.hpp"
#include "discrete/core/coordinate.hpp"
#include "discrete/core/domain.hpp"
#include "discrete/core/neighborhood.hpp"
#include "discrete/core/substate.hpp"
#include "discrete/core/model.hpp"

// Optimization Layers
#include "discrete/optimization/active_cells.hpp"

// Execution Engines
#include "discrete/execution/executor.hpp"
#include "discrete/execution/omp_executor.hpp"

// Utilities
#include "utils/io.hpp"

// Simulation Controller
#include "discrete/control/simulation.hpp"

namespace OpenCAL {
    // Optionally put convenience typedefs or wrappers here
}

#endif // OPENCAL_CPP_OPENCAL_HPP
