#pragma once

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
         * @brief Execute the sweep.
         *
         * @param current_parity The parity of the current time step (0 or 1).
         *                       Read from this parity, write to (1 - current_parity).
         * @param step The current simulation step number.
         */
        virtual void execute(int current_parity, Index step) = 0;

        /// Copy device-owned results back to host memory when a reader outside
        /// the run loop needs them (such as an explicit checkpoint save).  Host
        /// sweeps keep host memory authoritative and leave this empty.
        virtual void sync_host_state()
        {
        }
    };

} // namespace opencal::core
