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

// GPU 碰撞注册 — combinator 架构 (Phase 2)
// 所有碰撞模型 (BGK, MRT, TRT, Cumulant, Regularized, Smagorinsky, Wale, CentralMoment)
// 已统一迁移至 combinator 组合子架构。
#include <OpenCAL/dynamics/gpu_combinator_collision.hpp>

#endif // OPENCAL_ENABLE_CUDA
