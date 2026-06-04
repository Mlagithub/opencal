#pragma once

#include <assertor/assertor.h>
#include <cmath>

// =============================================================================
// Cold-path assertions — always enabled, no compile switch needed.
// Used in initialization, configuration loading, unit conversion.
//
// Usage: ASSERT_REQUIRE(tau > 0.5, kp::Assertor::AssertionFailed, "...");
// =============================================================================
// (ASSERT_REQUIRE is provided directly by <assertor/assertor.h>)


// =============================================================================
// Hot-path assertions — controlled by OPENCAL_ENABLE_HOT_ASSERTIONS.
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
// Physical safety guards — controlled by OPENCAL_ENABLE_HOT_SAFETY_GUARDS.
// Detects divergence: negative density, NaN, local Mach number ≥ c_s.
//
// CONSTRAINT D: These guards MUST use vectorized reduction masks
// (err_mask |= ...) rather than per-element branching, so they do not
// break CPU SIMD or GPU warp-level vectorization.
//
// Usage (inside collision collapse phase, where rho & u are in registers):
//   err_mask |= (static_cast<uint64_t>(rho <= 0.0))
//             | (static_cast<uint64_t>(std::isnan(rho)) << 1)
//             | (static_cast<uint64_t>(u.norm_sq() >= cs_sq) << 2);
// =============================================================================
#ifdef OPENCAL_ENABLE_HOT_SAFETY_GUARDS
    #define ASSERT_LBM_STABLE(rho, u_sq, cs_sq) do { \
        kp::Assertor::assert_condition((rho) > 0.0, \
            "LBM Instability: Negative density (rho <= 0)", \
            "rho > 0.0", \
            kp::Assertor::SourceLocation::current()); \
        kp::Assertor::assert_condition(!std::isnan(rho), \
            "LBM Instability: NaN density detected", \
            "!isnan(rho)", \
            kp::Assertor::SourceLocation::current()); \
        kp::Assertor::assert_condition((u_sq) < (cs_sq), \
            "LBM Instability: Local Mach number >= 1 (u^2 >= cs^2)", \
            "u_sq < cs_sq", \
            kp::Assertor::SourceLocation::current()); \
    } while(0)
#else
    #define ASSERT_LBM_STABLE(rho, u_sq, cs_sq) \
        do { (void)sizeof(rho); (void)sizeof(u_sq); (void)sizeof(cs_sq); } while(0)
#endif
