// ============================================================================
//  mpi_environment.cpp — MPI lifecycle via compi
// ============================================================================

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/io/logger.hpp>

#ifdef OPENCAL_ENABLE_MPI
#include <compi/compi.h>
#endif

namespace opencal::communication {

// ============================================================================
//  MpiGuard (singleton)
// ============================================================================

MpiGuard& MpiGuard::instance() {
    static MpiGuard guard;
    return guard;
}

// ============================================================================
//  MpiEnvironment
// ============================================================================

#ifdef OPENCAL_ENABLE_MPI
void MpiEnvironment::EnvDeleter::operator()(compi::Environment* env) const {
    delete env;  // triggers ~Environment() which calls MPI_Finalize
}
#endif

MpiEnvironment::MpiEnvironment() {
#ifdef OPENCAL_ENABLE_MPI
    // compi::Environment handles MPI_Init / MPI_Finalize internally.
    // Use unique_ptr so that if Context::for_comm() or anything below throws,
    // MPI_Finalize is still called via the deleter.
    env_ = std::unique_ptr<compi::Environment, EnvDeleter>(
        new compi::Environment{});

    // Query rank / size through compi's Context (may throw)
    auto& ctx = compi::Context::for_comm(MPI_COMM_WORLD);
    rank_ = ctx.rank();
    size_ = ctx.size();
    enabled_ = (size_ > 1);

    OPENCAL_INFO("MPI (via compi): rank ", rank_, "/", size_);
#else
    enabled_ = false;
    rank_ = 0;
    size_ = 1;
#endif

    MpiGuard::instance().set(rank_, size_, enabled_);
}

MpiEnvironment::~MpiEnvironment() = default;
// unique_ptr<compi::Environment, EnvDeleter> automatically calls
// delete on the compi::Environment, which triggers MPI_Finalize.

} // namespace opencal::communication
