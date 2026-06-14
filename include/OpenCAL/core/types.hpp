#pragma once

#include <cstddef>

// ── CUDA host/device annotation macro ──
#ifdef __CUDACC__
#define OPENCAL_HOST_DEVICE __host__ __device__
#else
#define OPENCAL_HOST_DEVICE
#endif

// ── span: use stlcompat backport for maximum portability (C++17 CUDA + C++23 MSVC) ──
#include <stlcompat/span.h>

namespace opencal::core {

// Base floating point type for the simulation.
// Can be changed to 'float' for single precision.
using real_t = double;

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
