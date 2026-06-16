// ============================================================================
//  gpu_collision_register.cu — GPU Collision Registry Aggregator (Phase 2)
// ============================================================================
//
//  This file is compiled by nvcc ONLY.  It includes all GPU collision
//  registration headers, which trigger static-init-time
//  OPENCAL_REGISTER_GPU_COLLISION calls — populating GpuCollisionRegistry
//  before main().
//
//  ⚠ These headers CANNOT be included from MSVC-compiled host code
//    (e.g., simulation.cpp) because they contain <<<...>>> kernel launch syntax.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/dynamics/relaxation/gpu_bgk_collision.hpp>
#include <OpenCAL/dynamics/relaxation/gpu_trt_collision.hpp>
#include <OpenCAL/dynamics/relaxation/gpu_mrt_collision.hpp>
#include <OpenCAL/dynamics/relaxation/gpu_cumulant_collision.hpp>
#include <OpenCAL/dynamics/relaxation/gpu_regularized_collision.hpp>
#include <OpenCAL/dynamics/relaxation/gpu_smagorinsky_collision.hpp>
#include <OpenCAL/dynamics/relaxation/gpu_wale_collision.hpp>

#endif // OPENCAL_ENABLE_CUDA
