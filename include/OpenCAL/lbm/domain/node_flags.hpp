#pragma once

#include <cstdint>

namespace opencal::lbm::domain {

/**
 * @brief Represents the physical nature of a lattice node.
 * 
 * Used during preprocessing and iteration. In the performance-critical hot path,
 * nodes are iterated via IndexLists rather than branching on NodeFlag.
 */
enum class NodeFlag : uint8_t {
    FLUID = 0,             // Bulk fluid node
    SOLID_BOUNCE_BACK = 1, // Solid node (no-slip, standard bounce-back)
    INLET_ZOUHE = 2,       // Inlet node (Zou-He velocity boundary)
    OUTLET_CONVECTIVE = 3  // Outlet node (Convective boundary)
};

} // namespace opencal::lbm::domain
