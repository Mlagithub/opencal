#pragma once
// ============================================================================
//  ISweepHost.hpp — representation-neutral compile-time sweep assembly
// ============================================================================
//
//  Compilation code registers sweeps through this interface instead of
//  downcasting to a concrete scheme.  A scheme that does not support a phase
//  returns false rather than silently dropping the sweep.

#include <OpenCAL/core/enums.hpp>

#include <memory>
#include <string>

namespace opencal::core
{
    class ISweep;
}

namespace opencal
{

    /**
     * @brief Compile-time assembly surface for phase-registered sweeps.
     *
     * The PDF scheme implements this today; a moment scheme can implement it later
     * without the pipeline knowing which representation it compiles.
     */
    class ISweepHost
    {
      public:
        virtual ~ISweepHost() = default;

        /// Compile-time assembly; returns false when the phase is unsupported.
        virtual bool add_sweep(SweepPhase phase, std::shared_ptr<core::ISweep> sweep,
                               std::string label = {}) = 0;
    };

} // namespace opencal
