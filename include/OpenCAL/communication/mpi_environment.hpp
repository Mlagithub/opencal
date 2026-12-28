#pragma once
// ============================================================================
//  mpi_environment.hpp — MPI lifecycle via compi abstraction layer
// ============================================================================
//
//  MpiEnvironment wraps compi's MPI initialisation / finalisation.
//  Create ONE instance early in main() — it must outlive all other
//  compi objects (Context, TopologyHandle, etc.).
//
//  MpiGuard is a lightweight singleton query object that can be used
//  anywhere to read rank / size without owning the MPI lifecycle.

#include <memory>
#include <string>

// compi is the sole MPI abstraction — OpenCAL never includes <mpi.h> directly.
#ifdef OPENCAL_ENABLE_MPI
namespace compi
{
    class Environment;
    class Context;
} // namespace compi
#endif

namespace opencal::communication
{

    // ============================================================================
    //  MpiGuard — singleton rank/size query (no MPI lifecycle ownership)
    // ============================================================================

    class MpiGuard
    {
      public:
        static MpiGuard &instance();

        int rank() const
        {
            return rank_;
        }
        int size() const
        {
            return size_;
        }
        bool enabled() const
        {
            return enabled_;
        }

      private:
        friend class MpiEnvironment;
        /// 单测要观察「多 rank 才有」的输出布局，但测试进程没有 MPI 环境；
        /// 只允许测试改写本进程的观测值，不涉及 MPI 生命周期。
        friend struct MpiGuardTestAccess;
        MpiGuard() = default;

        void set(int r, int s, bool e)
        {
            rank_ = r;
            size_ = s;
            enabled_ = e;
        }

        int rank_ = 0;
        int size_ = 1;
        bool enabled_ = false;
    };

    // ============================================================================
    //  MpiEnvironment — RAII MPI lifecycle via compi (create ONE in main())
    // ============================================================================

    class MpiEnvironment
    {
      public:
        MpiEnvironment();
        ~MpiEnvironment();

        MpiEnvironment(const MpiEnvironment &) = delete;
        MpiEnvironment &operator=(const MpiEnvironment &) = delete;

        int rank() const
        {
            return rank_;
        }
        int size() const
        {
            return size_;
        }
        bool enabled() const
        {
            return enabled_;
        }

      private:
        bool enabled_ = false;
        int rank_ = 0;
        int size_ = 1;

#ifdef OPENCAL_ENABLE_MPI
        // PIMPL: compi::Environment pointer wrapped in unique_ptr with a custom
        // deleter so that MPI_Finalize is always called even if the constructor
        // throws midway.  The deleter is defined in the .cpp where compi headers
        // are available.
        struct EnvDeleter
        {
            void operator()(compi::Environment *env) const;
        };
        std::unique_ptr<compi::Environment, EnvDeleter> env_;
#endif
    };

} // namespace opencal::communication
