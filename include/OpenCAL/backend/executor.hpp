#pragma once
// ============================================================================
//  executor.hpp — cold-path backend selection for node-local work
// ============================================================================
//
//  Node loops are their own hot path: they must stay in the same translation
//  unit as the body so the compiler can inline and vectorise them.  This header
//  therefore exposes a single enum plus two dispatch helpers; the enum is
//  resolved once at the entry of a stage, and each branch calls a static
//  template policy whose `execute_range`/`execute` inlines the loop body.
//
//  There is no per-node callback object and no per-node virtual call.  The Cuda
//  value exists only to reject the request explicitly until a device kernel is
//  provided at the stage level.

#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/types.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace opencal::backend
{

    template <class Callable>
    inline void run_range(BackendKind kind, core::Index begin, core::Index end, Callable &&body)
    {
        switch (kind)
        {
        case BackendKind::CpuSerial:
            CpuSerial::execute_range(begin, end, body);
            return;
        case BackendKind::CpuOmp:
            CpuOmp::execute_range(begin, end, body);
            return;
        case BackendKind::Cuda:
            throw std::invalid_argument(
                "backend: the Cuda kernel is not implemented for this stage; "
                "choose CpuSerial or CpuOmp");
        }
        throw std::invalid_argument("backend: unknown BackendKind");
    }

    template <class Callable>
    inline void run_for_each(BackendKind kind, core::span<const core::Index> indices,
                             Callable &&body)
    {
        switch (kind)
        {
        case BackendKind::CpuSerial:
            CpuSerial::execute(indices, body);
            return;
        case BackendKind::CpuOmp:
            CpuOmp::execute(indices, body);
            return;
        case BackendKind::Cuda:
            throw std::invalid_argument(
                "backend: the Cuda kernel is not implemented for this stage; "
                "choose CpuSerial or CpuOmp");
        }
        throw std::invalid_argument("backend: unknown BackendKind");
    }

    /// Run a per-node body that returns a stability mask, OR-ing the masks.
    ///
    /// A batch collision accumulates one uint64_t per node; a plain
    /// run_for_each would race on it under OpenMP.  The reduction keeps the
    /// parallel loop race-free without a per-node atomic.
    template <class Callable>
    inline std::uint64_t run_for_each_mask(BackendKind kind, core::span<const core::Index> indices,
                                           Callable &&body)
    {
        std::uint64_t mask = 0;
        switch (kind)
        {
        case BackendKind::CpuSerial:
            for (core::Index idx : indices)
                mask |= body(idx);
            return mask;
        case BackendKind::CpuOmp:
#ifdef _OPENMP
#pragma omp parallel for reduction(| : mask)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(indices.size()); ++i)
                mask |= body(indices[static_cast<std::size_t>(i)]);
#else
            for (core::Index idx : indices)
                mask |= body(idx);
#endif
            return mask;
        case BackendKind::Cuda:
            throw std::invalid_argument(
                "backend: the Cuda kernel is not implemented for this stage; "
                "choose CpuSerial or CpuOmp");
        }
        throw std::invalid_argument("backend: unknown BackendKind");
    }

    /// Run a range body that returns a stability mask, OR-ing the masks across
    /// iterations without atomic contention.
    template <class Callable>
    inline std::uint64_t run_range_mask(BackendKind kind, core::Index begin, core::Index end,
                                        Callable &&body)
    {
        std::uint64_t mask = 0;
        switch (kind)
        {
        case BackendKind::CpuSerial:
            for (core::Index index = begin; index < end; ++index)
                mask |= body(index);
            return mask;
        case BackendKind::CpuOmp:
        {
#ifdef _OPENMP
            const long long start = static_cast<long long>(begin);
            const long long finish = static_cast<long long>(end);
#pragma omp parallel for reduction(| : mask)
            for (long long index = start; index < finish; ++index)
                mask |= body(static_cast<core::Index>(index));
#else
            for (core::Index index = begin; index < end; ++index)
                mask |= body(index);
#endif
            return mask;
        }
        case BackendKind::Cuda:
            throw std::invalid_argument(
                "backend: the Cuda kernel is not implemented for this stage; "
                "choose CpuSerial or CpuOmp");
        }
        throw std::invalid_argument("backend: unknown BackendKind");
    }

} // namespace opencal::backend
