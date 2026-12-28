#pragma once

#include <OpenCAL/core/assert_policy.hpp>

#include <cmath>
#include <sstream>
#include <string>

namespace opencal::core
{
    /// Sink installed by the logging layer so core diagnostics stay free of
    /// I/O dependencies.  A null sink disables the diagnostic output.
    using HotStabilityLogSink = void (*)(const std::string &);
    inline HotStabilityLogSink &hot_stability_log_sink() noexcept
    {
        static HotStabilityLogSink sink = nullptr;
        return sink;
    }
    inline void set_hot_stability_log_sink(HotStabilityLogSink sink) noexcept
    {
        hot_stability_log_sink() = sink;
    }
    template <typename... Args> inline void log_hot_stability(const Args &...args)
    {
        HotStabilityLogSink sink = hot_stability_log_sink();
        if (sink == nullptr)
            return;
        std::ostringstream stream;
        (stream << ... << args);
        sink(stream.str());
    }
} // namespace opencal::core

// =============================================================================
// Cold-path assertions always enabled, no compile switch needed.
// Used in initialization, configuration loading, unit conversion.
//
// Usage: ASSERT_REQUIRE(tau > 0.5, kp::Assertor::AssertionFailed, "...");
// =============================================================================
// (ASSERT_REQUIRE is provided directly by <assertor/assertor.h>)

// =============================================================================
// Hot-path assertions controlled by OPENCAL_ENABLE_HOT_ASSERTIONS.
// When disabled, the macro body evaporates to a sizeof() no-op that the
// compiler eliminates entirely.  Zero overhead in Release builds.
//
// Usage: LBM_HOT_ASSERT(parity == 0 || parity == 1);
// =============================================================================
#ifdef OPENCAL_ENABLE_HOT_ASSERTIONS
#define LBM_HOT_ASSERT(cond)                                                                       \
    kp::Assertor::assert_condition((cond), "Hot path assertion failed: " #cond, #cond,             \
                                   kp::Assertor::SourceLocation::current())
#else
#define LBM_HOT_ASSERT(cond)                                                                       \
    do                                                                                             \
    {                                                                                              \
        (void)sizeof(cond);                                                                        \
    } while (0)
#endif

// =============================================================================
// Physical safety guards �?controlled by OPENCAL_ENABLE_HOT_SAFETY_GUARDS.
// Detects divergence: negative density, NaN, local Mach number �?c_s.
//
// CONSTRAINT D: These guards MUST use vectorized reduction masks
// (err_mask |= ...) rather than per-element branching, so they do not
// break CPU SIMD or GPU warp-level vectorization.
//
// Usage (inside collision collapse phase, where rho & u are in registers):
//   err_mask |= ASSERT_LBM_STABLE_MASK(rho, u_sq, cs_sq);
//
// NOTE: The design document refers to this macro as ASSERT_LBM_STABLE.
// The _MASK suffix in the implementation name emphasizes that this
// returns a bitmask to be OR-ed into an error accumulator, rather than
// performing a standalone branch/abort.
// =============================================================================
#ifdef OPENCAL_ENABLE_HOT_SAFETY_GUARDS
#define ASSERT_LBM_STABLE_MASK(rho, u_sq, cs_sq)                                                   \
    ((static_cast<uint64_t>((rho) <= 0.0)) | (static_cast<uint64_t>(std::isnan(rho)) << 1) |       \
     (static_cast<uint64_t>((u_sq) >= (cs_sq)) << 2))
#else
#define ASSERT_LBM_STABLE_MASK(rho, u_sq, cs_sq) (0ULL)
#endif

// =============================================================================
// Hot-path stability diagnostic — guarded by OPENCAL_ENABLE_HOT_SAFETY_GUARDS.
//
// Two variants:
//   OPENCAL_HOT_STABILITY_CHECK      — full check (rho<=0, NaN, Ma>1)
//   OPENCAL_HOT_STABILITY_CHECK_MACH — Mach-number only (for scalar φ where
//                                      rho≤0 is normal; φ ∈ [φ_A, φ_B] can be negative).
//
// Call only when the bitmask is non-zero, to avoid polluting the hot loop.
// =============================================================================
#ifdef OPENCAL_ENABLE_HOT_SAFETY_GUARDS
#define OPENCAL_HOT_STABILITY_CHECK(rho, u_sq, cs_sq, idx)                                         \
    do                                                                                             \
    {                                                                                              \
        if ((rho) <= core::real_t(0))                                                              \
            core::log_hot_stability("STABILITY: rho=", (rho), " <= 0 at idx=", (idx));             \
        if (std::isnan(static_cast<double>(rho)))                                                  \
            core::log_hot_stability("STABILITY: rho=NaN at idx=", (idx));                          \
        if ((u_sq) >= (cs_sq))                                                                     \
            core::log_hot_stability("STABILITY: |u|^2=", (u_sq), " >= cs^2=", (cs_sq),             \
                                    " at idx=", (idx));                                            \
    } while (0)
/// Mach-only check: for scalar distributions where rho (= φ) can be negative.
#define OPENCAL_HOT_STABILITY_CHECK_MACH(rho, u_sq, cs_sq, idx)                                    \
    do                                                                                             \
    {                                                                                              \
        if (std::isnan(static_cast<double>(rho)))                                                  \
            core::log_hot_stability("STABILITY: phi=NaN at idx=", (idx));                          \
        if ((u_sq) >= (cs_sq))                                                                     \
            core::log_hot_stability("STABILITY: |u|^2=", (u_sq), " >= cs^2=", (cs_sq),             \
                                    " at idx=", (idx));                                            \
        if ((rho) > core::real_t(10) || (rho) < core::real_t(-10))                                 \
            core::log_hot_stability("STABILITY: phi=", (rho), " out of range at idx=", (idx));     \
    } while (0)
#else
#define OPENCAL_HOT_STABILITY_CHECK(rho, u_sq, cs_sq, idx) ((void)0)
#define OPENCAL_HOT_STABILITY_CHECK_MACH(rho, u_sq, cs_sq, idx) ((void)0)
#endif
