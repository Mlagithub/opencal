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

#include <OpenCAL/boundaries/wall/gpu_bounce_back.hpp>
#include <OpenCAL/boundaries/wall/gpu_moving_wall.hpp>
#include <OpenCAL/boundaries/periodic/gpu_periodic.hpp>
#include <OpenCAL/boundaries/inlet_outlet/velocity_inlet/gpu_equilibrium_inlet.hpp>
#include <OpenCAL/boundaries/inlet_outlet/outflow/gpu_convective_outflow.hpp>
#include <OpenCAL/boundaries/inlet_outlet/pressure_bc/gpu_anti_bounce_back.hpp>
#include <OpenCAL/boundaries/inlet_outlet/velocity_inlet/gpu_nee_inlet.hpp>

#endif // OPENCAL_ENABLE_CUDA
