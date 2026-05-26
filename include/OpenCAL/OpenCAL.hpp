#ifndef OPENCAL_CPP_OPENCAL_HPP
#define OPENCAL_CPP_OPENCAL_HPP

// Core Data Structures
#include "core/types.hpp"
#include "core/coordinate.hpp"
#include "core/domain.hpp"
#include "core/neighborhood.hpp"
#include "core/substate.hpp"
#include "core/model.hpp"

// Optimization Layers
#include "optimization/active_cells.hpp"

// Execution Engines
#include "execution/executor.hpp"
#include "execution/omp_executor.hpp"

// Utilities
#include "utils/io.hpp"

// Simulation Controller
#include "control/simulation.hpp"

namespace OpenCAL {
    // Optionally put convenience typedefs or wrappers here
}

#endif // OPENCAL_CPP_OPENCAL_HPP
