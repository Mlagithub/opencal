#pragma once

#include <OpenCAL/core/step_schedule.hpp>
#include <OpenCAL/core/types.hpp>

#include <cstdint>

namespace opencal::core {

/**
 * @brief Executes the stages declared by a scheme's schedule.
 *
 * The driver only reads the schedule and invokes stages; it never assumes a
 * particular storage layout. Keeping execution behind this interface lets a
 * backend fuse stages without changing the driver or the schedule data.
 */
class IStepScheme {
public:
    virtual ~IStepScheme() = default;

    virtual const StepSchedule& schedule() const = 0;

    /// Executes one logical stage. Stages without a node range receive an empty span.
    virtual void execute(StepStage stage,
                         core::span<const core::Index> nodes,
                         int parity) = 0;

    /// Whether the most recently executed schedule committed a step.
    ///
    /// A scheme that checks stability during Swap may reject a step; a driver
    /// must then stop without observing the result.  Schemes without a commit
    /// barrier always report true.
    virtual bool step_completed() const { return true; }

    /// Step counter reached by the most recent committed step.  A driver that
    /// owns scheduling metadata reads it after the schedule ran; schemes that
    /// leave the counter to their caller return zero.
    virtual core::Index step_index() const { return 0; }

    /// Parity of the layer the next step reads.  Distribution schemes flip it
    /// internally and report it here so observers see the same value as the
    /// sweep loop.
    virtual int current_parity() const { return 0; }

    /// Stability mask produced by the most recent step.  Drivers that run the
    /// scheme through sweeps read it from the sweep, so a scheme forwarding
    /// its collision operator's mask must override this.
    virtual std::uint64_t last_error_mask() const { return 0; }
};

/**
 * @brief Advances one step by executing the scheme's stages in declared order.
 *
 * This is the only place that turns a schedule into calls.  A driver therefore
 * depends on the interface alone, and a scheme changes its order by changing
 * data rather than by editing a loop.
 */
inline void execute_scheduled_step(IStepScheme &scheme,
                                   core::span<const core::Index> nodes,
                                   int parity)
{
    for (StepStage stage : scheme.schedule().stages())
        scheme.execute(stage, nodes, parity);
}

} // namespace opencal::core
