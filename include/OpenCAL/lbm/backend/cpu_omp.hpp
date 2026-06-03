#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <span>

namespace opencal::lbm::backend {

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
    static void execute(std::span<const core::Index> indices, Callable&& func) {
        const core::Index size = indices.size();
        #pragma omp parallel for
        for (core::Index i = 0; i < size; ++i) {
            func(indices[i]);
        }
    }

    /**
     * @brief Executes a callable over a continuous range in parallel.
     */
    template <typename Callable>
    static void execute_range(core::Index start, core::Index end, Callable&& func) {
        #pragma omp parallel for
        for (core::Index idx = start; idx < end; ++idx) {
            func(idx);
        }
    }
};

} // namespace opencal::lbm::backend
