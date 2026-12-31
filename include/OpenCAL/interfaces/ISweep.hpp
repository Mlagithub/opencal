#pragma once

#include <OpenCAL/core/step_context.hpp>
#include <OpenCAL/core/types.hpp>

#include <cstdint>

namespace opencal::core
{

    /**
     * @brief Base interface for all execution units (Sweeps) in the LBM pipeline.
     */
    class ISweep
    {
      public:
        virtual ~ISweep() = default;

        /**
         * @brief Execute the sweep for the supplied step context.
         *
         * An empty `context.tile` covers the sweep's full configured domain.
         */
        virtual void execute(const StepContext &context) = 0;

        /// Copy device-owned results back to host memory when a reader outside
        /// the run loop needs them (such as an explicit checkpoint save).  Host
        /// sweeps keep host memory authoritative and leave this empty.
        virtual void sync_host_state()
        {
        }
    };

} // namespace opencal::core
