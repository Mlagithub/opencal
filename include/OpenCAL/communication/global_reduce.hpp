#pragma once
// ============================================================================
//  global_reduce.hpp — MPI collective reductions (delegates to compi)
// ============================================================================
//
//  All reduction operations use compi::collectives — no raw MPI calls.
//  This keeps OpenCAL compliant with the architectural rule that compi
//  is the sole MPI abstraction layer.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>

namespace opencal::communication {

/// Global sum reduction (MPI_SUM) via compi::collectives::allreduce.
core::real_t global_sum(core::real_t local_val);

/// Global maximum reduction (MPI_MAX) via compi::collectives::allreduce.
core::real_t global_max(core::real_t local_val);

/// Global sum reduction for 3D vectors — three per-component allreduce
/// calls via compi::collectives::allreduce.
core::Vector<core::real_t, 3> global_sum_vec(
    const core::Vector<core::real_t, 3>& local);

} // namespace opencal::communication
