#pragma once

#include <cstddef>
#include <cstdint>

// ── CUDA host/device annotation macro ──
#ifdef __CUDACC__
#define OPENCAL_HOST_DEVICE __host__ __device__
#else
#define OPENCAL_HOST_DEVICE
#endif

// ── span: use stlcompat backport for maximum portability (C++17 CUDA + C++23 MSVC) ──
#include <stlcompat/span.h>

namespace opencal::core {

// Compute precision: the arithmetic type used by dynamics and combinators.
// The element type held in memory is independent of it (StorageKind/ValueCodec).
// -DOPENCAL_COMPUTE_FLOAT=ON selects single precision.
#if defined(OPENCAL_REAL_T_FLOAT)
using real_t = float;
#else
using real_t = double;
#endif

// Distinguishes compute precision from storage element type where both appear.
using compute_t = real_t;

// Element type physically stored in a field buffer.
// F64/F32 are plain floating point; I16 is a quantized (codec-based) layout.
enum class StorageKind : std::uint8_t { F64 = 0, F32 = 1, I16 = 2 };

// 1D flattened index for accessing grids and fields
using Index = std::size_t;

// span type — unified via stlcompat for all compiler / CUDA combinations
template <typename T, std::size_t Extent = kp::dynamic_extent>
using span = kp::span<T, Extent>;

// ── CUDA C++17 backports for C++20 std:: features used in the codebase ──
#if !defined(__cpp_lib_type_identity) || __cpp_lib_type_identity < 201806L
template <typename T>
struct type_identity { using type = T; };
#else
#include <type_traits>
template <typename T>
struct type_identity : std::type_identity<T> {};
#endif

} // namespace opencal::core
