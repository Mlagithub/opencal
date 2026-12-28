#pragma once

#include <cstddef>
#include <cstdint>

// Core enums (RepresentationKind, BackendKind, StepStage, SgsVariant, ...) are
// part of the shared vocabulary of every stage and are dependency-free.
#include <OpenCAL/core/enums.hpp>

// ── CUDA host/device annotation macro ──
#ifdef __CUDACC__
#define OPENCAL_HOST_DEVICE __host__ __device__
#else
#define OPENCAL_HOST_DEVICE
#endif

// ── span: use stlcompat backport for maximum portability (C++17 CUDA + C++23 MSVC) ──
#include <stlcompat/span.h>

namespace opencal::core
{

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

    // 1D flattened index for accessing grids and fields
    using Index = std::size_t;

    // span type — unified via stlcompat for all compiler / CUDA combinations
    template <typename T, std::size_t Extent = kp::dynamic_extent> using span = kp::span<T, Extent>;

    /// Clock of one refinement level when a driver advances a static hierarchy.
    /// Coarse and fine schemes keep independent step/parity counters, so a restart
    /// must persist every level's clock instead of inferring them from one number.
    struct LevelClock
    {
        int level = 0;
        Index step = 0;
        int parity = 0;
    };

// ── CUDA C++17 backports for C++20 std:: features used in the codebase ──
#if !defined(__cpp_lib_type_identity) || __cpp_lib_type_identity < 201806L
    template <typename T> struct type_identity
    {
        using type = T;
    };
#else
#include <type_traits>
    template <typename T> struct type_identity : std::type_identity<T>
    {
    };
#endif

} // namespace opencal::core
