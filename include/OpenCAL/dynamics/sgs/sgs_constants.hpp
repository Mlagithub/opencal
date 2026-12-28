#pragma once
// ============================================================================
//  sgs_constants.hpp — default LES constants shared by every consumer
// ============================================================================
//
//  The configuration schema, the PDF configuration reader and the Moment
//  wrapper all share these defaults, so one definition keeps every consumer in
//  step.  Keeping the numbers in a dependency-free header lets device-compiled
//  SGS models include them without pulling the host configuration parser into
//  a CUDA translation unit.

#include <OpenCAL/core/types.hpp>

#include <cmath>

namespace opencal::dynamics
{

    /// Square root shared by the host and device SGS evaluators.  The CUDA toolchain
    /// cannot guarantee that std::sqrt is callable from device code, so the device
    /// pass calls the math intrinsic directly while the host pass keeps the
    /// standard library rounding.  Both representations then run one expression
    /// instead of keeping separate formulas that could drift in precision.
    OPENCAL_HOST_DEVICE inline core::real_t sgs_sqrt(core::real_t x)
    {
#if defined(__CUDA_ARCH__)
        return ::sqrt(x);
#else
        return std::sqrt(x);
#endif
    }

    /// Smagorinsky constant used when Physics.SmagorinskyCs is absent.
    inline constexpr core::real_t kDefaultSmagorinskyCs = core::real_t(0.1);

    /// WALE constant used when Physics.WaleCw is absent.
    inline constexpr core::real_t kDefaultWaleCw = core::real_t(0.5);

} // namespace opencal::dynamics
