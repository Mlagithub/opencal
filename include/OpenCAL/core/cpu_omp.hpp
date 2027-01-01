#pragma once

#include <OpenCAL/core/types.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace opencal::backend
{

    /**
     * @brief An OpenMP parallel execution backend.
     *
     * Leverages multi-core CPUs via OpenMP worksharing directives.
     */
    class CpuOmp
    {
      public:
        /**
         * @brief Selects the thread count for subsequent parallel regions.
         *
         * @param threads Positive value fixes the pool size; 0 keeps the OpenMP
         *                default (OMP_NUM_THREADS or every available core).
         */
        static void set_threads(int threads)
        {
#ifdef _OPENMP
            if (threads > 0)
                omp_set_num_threads(threads);
#else
            (void)threads;
#endif
        }

        /// Thread count the next parallel region will use.
        static int max_threads()
        {
#ifdef _OPENMP
            return omp_get_max_threads();
#else
            return 1;
#endif
        }
        /**
         * @brief Executes a callable over a list of indices in parallel.
         */
        template <typename Callable>
        static void execute(core::span<const core::Index> indices, Callable &&func)
        {
            const long long size = static_cast<long long>(indices.size());
#pragma omp parallel for
            for (long long i = 0; i < size; ++i)
            {
                func(indices[i]);
            }
        }

        /**
         * @brief Executes a callable over a continuous range in parallel.
         */
        template <typename Callable>
        static void execute_range(core::Index start, core::Index end, Callable &&func)
        {
            long long s = static_cast<long long>(start);
            long long e = static_cast<long long>(end);
#pragma omp parallel for
            for (long long idx = s; idx < e; ++idx)
            {
                func(idx);
            }
        }
    };

} // namespace opencal::backend
