#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <cmath>

// =============================================================================
// Cold-path assertions â€?always enabled, no compile switch needed.
// Used in initialization, configuration loading, unit conversion.
//
// Usage: ASSERT_REQUIRE(tau > 0.5, kp::Assertor::AssertionFailed, "...");
// =============================================================================
// (ASSERT_REQUIRE is provided directly by <assertor/assertor.h>)


// =============================================================================
// Hot-path assertions â€?controlled by OPENCAL_ENABLE_HOT_ASSERTIONS.
// When disabled, the macro body evaporates to a sizeof() no-op that the
// compiler eliminates entirely.  Zero overhead in Release builds.
//
// Usage: LBM_HOT_ASSERT(parity == 0 || parity == 1);
// =============================================================================
#ifdef OPENCAL_ENABLE_HOT_ASSERTIONS
    #define LBM_HOT_ASSERT(cond) \
        kp::Assertor::assert_condition((cond), \
            "Hot path assertion failed: " #cond, \
            #cond, \
            kp::Assertor::SourceLocation::current())
#else
    #define LBM_HOT_ASSERT(cond) do { (void)sizeof(cond); } while(0)
#endif


// =============================================================================
// Physical safety guards â€?controlled by OPENCAL_ENABLE_HOT_SAFETY_GUARDS.
// Detects divergence: negative density, NaN, local Mach number â‰?c_s.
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
    #define ASSERT_LBM_STABLE_MASK(rho, u_sq, cs_sq) \
        ((static_cast<uint64_t>((rho) <= 0.0))       \
       | (static_cast<uint64_t>(std::isnan(rho)) << 1) \
       | (static_cast<uint64_t>((u_sq) >= (cs_sq)) << 2))
#else
    #define ASSERT_LBM_STABLE_MASK(rho, u_sq, cs_sq) (0ULL)
#endif
