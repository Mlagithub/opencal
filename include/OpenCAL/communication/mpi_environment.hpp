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
        /// RAII 布局覆盖：在作用域内改写本进程观测到的 rank/size/enabled，
        /// 析构恢复进入前状态。用于单进程显式驱动分解路径（等价于真实 MPI
        /// 布局）以及嵌入调用；全局状态必须成对恢复，不跨作用域泄漏。
        class LayoutScope
        {
          public:
            LayoutScope(int rank, int size, bool enabled)
                : previous_rank_(MpiGuard::instance().rank_),
                  previous_size_(MpiGuard::instance().size_),
                  previous_enabled_(MpiGuard::instance().enabled_)
            {
                MpiGuard::instance().set(rank, size, enabled);
            }
            ~LayoutScope()
            {
                MpiGuard::instance().set(previous_rank_, previous_size_, previous_enabled_);
            }
            LayoutScope(const LayoutScope &) = delete;
            LayoutScope &operator=(const LayoutScope &) = delete;

          private:
            int previous_rank_;
            int previous_size_;
            bool previous_enabled_;
        };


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
