// ============================================================================
//  gpu_boundary_register.cu — Pull in all GPU boundary registrations
// ============================================================================
//  This file is compiled by nvcc only.  Including the registration headers
//  here triggers the static OPENCAL_REGISTER_GPU_BOUNDARY calls, populating
//  the GpuBoundaryRegistry before main().
//
//  These headers CANNOT be included from MSVC-compiled host code (e.g.,
//  simulation.cpp) because they contain <<<...>>> kernel launch syntax.

#ifdef OPENCAL_ENABLE_CUDA

#include "boundaries/gpu_convective_outflow.hpp"
#include "boundaries/gpu_zero_gradient.hpp"
#include "boundaries/gpu_anti_bounce_back.hpp"
#include "boundaries/gpu_equilibrium_inlet.hpp"
#include "boundaries/gpu_nee_inlet.hpp"
#include "boundaries/gpu_bounce_back.hpp"
#include "boundaries/gpu_moving_wall.hpp"

#endif // OPENCAL_ENABLE_CUDA
