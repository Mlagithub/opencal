// ============================================================================
//  global_reduce.cpp — MPI collective reductions via compi::collectives
// ============================================================================
//
//  All operations delegate to compi::collectives.  No raw MPI calls.
//  When MPI is disabled, the local value is returned unchanged.

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>

#ifdef OPENCAL_ENABLE_MPI
#include <compi/compi.h>
#include <compi/collectives.h>
#endif

namespace opencal::communication {

#ifdef OPENCAL_ENABLE_MPI
namespace {
    /// Cached compi Context — avoids repeated for_comm() lookups.
    compi::Context& mpi_ctx() {
        static compi::Context& ctx = compi::Context::for_comm(MPI_COMM_WORLD);
        return ctx;
    }
}  // anon namespace
#endif

core::real_t global_sum(core::real_t local_val) {
#ifdef OPENCAL_ENABLE_MPI
    auto& guard = MpiGuard::instance();
    if (guard.enabled())
        return compi::collectives::allreduce(mpi_ctx(), local_val, MPI_SUM);
#endif
    return local_val;
}

core::real_t global_max(core::real_t local_val) {
#ifdef OPENCAL_ENABLE_MPI
    auto& guard = MpiGuard::instance();
    if (guard.enabled())
        return compi::collectives::allreduce(mpi_ctx(), local_val, MPI_MAX);
#endif
    return local_val;
}

core::Vector<core::real_t, 3> global_sum_vec(
    const core::Vector<core::real_t, 3>& local)
{
#ifdef OPENCAL_ENABLE_MPI
    auto& guard = MpiGuard::instance();
    if (guard.enabled()) {
        auto& ctx = mpi_ctx();
        return {
            compi::collectives::allreduce(ctx, local[0], MPI_SUM),
            compi::collectives::allreduce(ctx, local[1], MPI_SUM),
            compi::collectives::allreduce(ctx, local[2], MPI_SUM)
        };
    }
#endif
    return local;
}

bool global_land(bool local_val) {
#ifdef OPENCAL_ENABLE_MPI
    auto& guard = MpiGuard::instance();
    if (guard.enabled()) {
        int local_int = local_val ? 1 : 0;
        int global_int = compi::collectives::allreduce(mpi_ctx(), local_int, MPI_LAND);
        return global_int != 0;
    }
#endif
    return local_val;
}

bool global_lor(bool local_val) {
#ifdef OPENCAL_ENABLE_MPI
    auto& guard = MpiGuard::instance();
    if (guard.enabled()) {
        int local_int = local_val ? 1 : 0;
        int global_int = compi::collectives::allreduce(mpi_ctx(), local_int, MPI_LOR);
        return global_int != 0;
    }
#endif
    return local_val;
}

} // namespace opencal::communication
