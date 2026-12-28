#pragma once
// ============================================================================
//  IStabilitySweep.hpp — sweeps that report a stability error mask
// ============================================================================

#include <OpenCAL/interfaces/ISweep.hpp>

#include <cstdint>

namespace opencal::core
{

    /**
     * @brief Sweep whose dynamics can report a numerical failure mask.
     *
     * Only sweeps that actually aggregate a collision error implement this; the
     * pdf scheme caches the interface at registration time, so the per-step
     * stability check never downcasts.
     */
    class IStabilitySweep : public ISweep
    {
      public:
        virtual std::uint64_t last_error_mask() const = 0;

        /// Called once per step, before the phase that can raise the mask.
        virtual void reset_error_mask()
        {
        }
    };

} // namespace opencal::core
