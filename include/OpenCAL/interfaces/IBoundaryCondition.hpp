#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::core
{

    /**
     * @brief Per-call inputs for a boundary condition.
     *
     * A distribution boundary needs the parity it should fill and, for time
     * dependent conditions (a ramped inflow), the step it is being applied at.
     * A representation that needs views carries its own context type.
     */
    struct BoundaryContext
    {
        int parity = 0;
        std::uint64_t step = 0;
    };

    /**
     * @brief Boundary treatment bound to one patch.
     *
     * Patch geometry is captured at construction (including the flat node list
     * the projection iterates), so applying the condition does not look up
     * patch metadata per node.  The stage argument lets a condition contribute
     * at the stage where its scheme expects it, so one list of conditions
     * serves a push, pull or HOME update.
     */
    template <class Context = BoundaryContext> class IBoundaryCondition
    {
      public:
        virtual ~IBoundaryCondition() = default;

        virtual void apply(StepStage stage, const Context &context) = 0;
    };

} // namespace opencal::core
