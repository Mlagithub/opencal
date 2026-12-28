#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::backend
{

    /**
     * @brief Placeholder concept documentation for Execution Policies.
     *
     * Any ExecutionPolicy must provide static methods:
     *
     *   template <typename Callable>
     *   static void execute(core::span<const core::Index> indices, Callable&& func);
     *
     *   template <typename Callable>
     *   static void execute_range(core::Index start, core::Index end, Callable&& func);
     */
    struct ExecutionPolicy
    {
    };

} // namespace opencal::backend
