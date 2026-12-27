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

// Hot-path helpers callable from both host and device code.  The host
// compiler's force-inline spelling is not valid for device functions under
// nvcc, so the CUDA branch spells the qualifiers explicitly; host-only builds
// keep a plain inline specifier.
#ifdef __CUDACC__
#define OPENCAL_HD_FORCEINLINE __host__ __device__ __forceinline__
#else
#define OPENCAL_HD_FORCEINLINE inline
#endif

// Hot-path inlining hints for host code.  The moment gather calls the
// equilibrium and reconstruction helpers nine times per node, so a missed
// inline there costs far more than the extra code.
#if defined(_MSC_VER)
#define OPENCAL_FORCEINLINE __forceinline
#define OPENCAL_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define OPENCAL_FORCEINLINE inline __attribute__((always_inline))
#define OPENCAL_NOINLINE __attribute__((noinline))
#else
#define OPENCAL_FORCEINLINE inline
#define OPENCAL_NOINLINE
#endif
