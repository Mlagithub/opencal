#pragma once

#include <cstddef>

namespace opencal::core {

// Base floating point type for the simulation. 
// Can be changed to 'float' for single precision.
using real_t = double;

// 1D flattened index for accessing grids and fields
using Index = std::size_t;

} // namespace opencal::core
