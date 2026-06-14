#pragma once
// ============================================================================
//  lattice_macros.hpp — OPENCAL_HOST_DEVICE macro for CPU/GPU shared code
// ============================================================================
//
//  When compiling with nvcc, __host__ __device__ qualifiers are required for
//  functions called from GPU kernels.  When compiling with a host-only compiler
//  (gcc/clang/msvc), these qualifiers are omitted.
//
//  Usage:
//    static OPENCAL_HOST_DEVICE constexpr int c(int i, int d) { ... }
//

// NOTE: tensor.hpp also defines/undefs OPENCAL_HOST_DEVICE locally.
// Use OPENCAL_HOST_DEV to avoid collision.

#ifdef __CUDACC__
#define OPENCAL_HOST_DEV __host__ __device__
#else
#define OPENCAL_HOST_DEV
#endif
