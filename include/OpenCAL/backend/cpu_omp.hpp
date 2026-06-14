#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::backend {

/**
 * @brief An OpenMP parallel execution backend.
 * 
 * Leverages multi-core CPUs via OpenMP worksharing directives.
 */
class CpuOmp {
public:
    /**
     * @brief Executes a callable over a list of indices in parallel.
     */
    template <typename Callable>
    static void execute(core::span<const core::Index> indices, Callable&& func) {
        const long long size = static_cast<long long>(indices.size());
        #pragma omp parallel for
        for (long long i = 0; i < size; ++i) {
            func(static_cast<core::Index>(i));
        }
    }

    /**
     * @brief Executes a callable over a continuous range in parallel.
     */
    template <typename Callable>
    static void execute_range(core::Index start, core::Index end, Callable&& func) {
        long long s = static_cast<long long>(start);
        long long e = static_cast<long long>(end);
        #pragma omp parallel for
        for (long long idx = s; idx < e; ++idx) {
            func(static_cast<core::Index>(idx));
        }
    }
};

} // namespace opencal::backend
