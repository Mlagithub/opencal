#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::backend
{

    /**
     * @brief A generic serial execution backend.
     *
     * Provides parallelFor-like semantics but executes serially. Useful for debugging
     * and providing a baseline before injecting OpenMP or CUDA backends.
     */
    class CpuSerial
    {
      public:
        /**
         * @brief Executes a callable over a list of sparse indices.
         *
         * @tparam Callable Function object taking a single `core::Index` as argument.
         * @param indices Span of active indices (e.g. from IndexLists).
         * @param func The kernel function to execute per index.
         */
        template <typename Callable>
        static void execute(core::span<const core::Index> indices, Callable &&func)
        {
            for (core::Index idx : indices)
            {
                func(idx);
            }
        }

        /**
         * @brief Executes a callable over a continuous range of indices [start, end).
         *
         * @tparam Callable Function object taking a single `core::Index` as argument.
         * @param start Starting index.
         * @param end Ending index (exclusive).
         * @param func The kernel function to execute per index.
         */
        template <typename Callable>
        static void execute_range(core::Index start, core::Index end, Callable &&func)
        {
            for (core::Index idx = start; idx < end; ++idx)
            {
                func(idx);
            }
        }
    };

} // namespace opencal::backend
