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

/// Global logical-AND reduction (MPI_LAND) via compi::collectives::allreduce.
/// Returns true only if ALL ranks contribute true.
/// Used for convergence: all ranks must reach steady state.
bool global_land(bool local_val);

/// Global logical-OR reduction (MPI_LOR) via compi::collectives::allreduce.
/// Returns true if ANY rank contributes true.
/// Used for divergence: any rank detecting instability stops all.
bool global_lor(bool local_val);

} // namespace opencal::communication
