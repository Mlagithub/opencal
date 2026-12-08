#pragma once

#include <OpenCAL/core/step_schedule.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::core {

/**
 * @brief Per-call inputs for a boundary condition.
 *
 * A distribution boundary only needs the parity it should fill.  A
 * representation that needs views or step metadata supplies its own context
 * type as the template argument below.
 */
struct BoundaryContext {
    int parity = 0;
};

/**
 * @brief Boundary treatment bound to one patch.
 *
 * Patch geometry is captured at construction, so applying the condition does
 * not look up patch metadata per node.  The stage argument lets a condition
 * contribute at the stage where its scheme expects it, so one list of
 * conditions serves a push, pull or HOME update.
 */
template <class Context = BoundaryContext>
class IBoundaryCondition {
public:
    virtual ~IBoundaryCondition() = default;

    virtual void apply(StepStage stage,
                       span<const Index> nodes,
                       const Context& context) = 0;
};

} // namespace opencal::core
