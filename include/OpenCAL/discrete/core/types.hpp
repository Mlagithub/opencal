#ifndef OPENCAL_CPP_CORE_TYPES_HPP
#define OPENCAL_CPP_CORE_TYPES_HPP

#include <cstdint>

namespace OpenCAL::Discrete {

/**
 * @brief Represents the boundary condition of the cellular space.
 */
enum class BoundaryCondition {
    Flat,     ///< Non-toroidal cellular space
    Toroidal  ///< Toroidal cellular space (wraps around)
};

/**
 * @brief Represents the optimization strategy used by the cellular automaton.
 */
enum class OptimizationStrategy {
    None,               ///< No optimization
    ActiveCellsNaive,   ///< Naive active cells tracking
    ActiveCellsCLL,     ///< Optimal active cells tracking using Contiguous Linked List
    ActiveCellsOmp      ///< Thread-safe active cells tracking for OpenMP
};

// Common type aliases for cell values
using Byte = int8_t;
using Int = int32_t;
using Real = double;

} // namespace OpenCAL::Discrete

#endif // OPENCAL_CPP_CORE_TYPES_HPP
