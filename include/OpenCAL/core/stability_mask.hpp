#pragma once
// ============================================================================
//  stability_mask.hpp — host/device shared stability mask calculation
// ============================================================================
//
//  The stability mask is a correctness facility, not an optional diagnostic:
//  CPU collision and GPU collision must raise identical bits for identical
//  states.  Both sides call these functions instead of open-coding comparisons.

#include <OpenCAL/core/types.hpp>

#include <cstdint>

namespace opencal::core
{
    inline constexpr std::uint64_t kStabilityBitNegativeDensity = 1ULL << 0;
    inline constexpr std::uint64_t kStabilityBitNotANumber = 1ULL << 1;
    inline constexpr std::uint64_t kStabilityBitMachExceeded = 1ULL << 2;

    /// Fluid stability mask: bit 0 density <= 0, bit 1 NaN density, bit 2
    /// |u|^2 >= cs^2.  The branchless form keeps the mask accumulation
    /// vectorizable on the host and lock-step on the device; self-comparison
    /// detects NaN without pulling a host-only math overload into device code.
    OPENCAL_HOST_DEVICE inline std::uint64_t stability_mask(real_t density, real_t velocity_squared,
                                                            real_t sound_speed_squared)
    {
        std::uint64_t mask = 0;
        mask |= static_cast<std::uint64_t>(density <= real_t(0)) * kStabilityBitNegativeDensity;
        mask |= static_cast<std::uint64_t>(density != density) * kStabilityBitNotANumber;
        mask |= static_cast<std::uint64_t>(velocity_squared >= sound_speed_squared) *
                kStabilityBitMachExceeded;
        return mask;
    }

    /// Passive scalar stability mask: the scalar may legitimately be negative,
    /// so only non-finite values and the Mach limit are reported.
    OPENCAL_HOST_DEVICE inline std::uint64_t scalar_stability_mask(real_t scalar,
                                                                   real_t velocity_squared,
                                                                   real_t sound_speed_squared)
    {
        std::uint64_t mask = 0;
        mask |= static_cast<std::uint64_t>(scalar != scalar) * kStabilityBitNotANumber;
        mask |= static_cast<std::uint64_t>(velocity_squared >= sound_speed_squared) *
                kStabilityBitMachExceeded;
        return mask;
    }
} // namespace opencal::core
