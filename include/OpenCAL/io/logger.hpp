#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/safety_guards.hpp>

#include <logstream/log_stream.h>

#ifdef OPENCAL_ENABLE_MPI
#include <OpenCAL/communication/mpi_environment.hpp>
#endif

#include <string>
#include <utility>

namespace opencal::io
{

    // =============================================================================
    // Log level
    //
    // Convention follows spdlog / glog / Python logging:
    //   Trace < Debug < Info < Warn < Error < Fatal
    // Lower numeric value = more verbose.
    // =============================================================================
    enum class Level
    {
        Trace = 0,
        Debug = 1,
        Info = 2,
        Warn = 3,
        Error = 4,
        Fatal = 5
    };

    namespace detail
    {
        inline const char *level_prefix(Level lv)
        {
            switch (lv)
            {
            case Level::Trace:
                return "[TRACE] ";
            case Level::Debug:
                return "[DEBUG] ";
            case Level::Info:
                return "[INFO]  ";
            case Level::Warn:
                return "[WARN]  ";
            case Level::Error:
                return "[ERROR] ";
            case Level::Fatal:
                return "[FATAL] ";
            }
            return "";
        }

        /// Thread-local override: when true, Info/Warn messages are forced to
        /// screen on ALL ranks (bypasses the root-only screen filter).
        /// Set by OPENCAL_INFO_ALL / ScopedShowAll.
        inline thread_local bool g_force_message_show = false;

    } // namespace detail

    // =============================================================================
    // Core log function — the ONLY place kp::io is referenced for output.
    //
    // Architecture (3-stream split):
    //   kp::io::message  — screen only  (root-only in MPI)
    //   kp::io::logger   — file only    (show_on_screen=false, rank 0 sink)
    //   kp::io::error    — screen+file  (all-ranks screen, [Rn] prefix)
    //
    // Routing:
    //   Error / Fatal → kp::io::error                     (screen all + file r0)
    //   Warn          → kp::io::message + kp::io::logger   (screen root + file r0)
    //   Info etc.     → kp::io::message + kp::io::logger   (screen root + file r0)
    //
    // OPENCAL_INFO_ALL / ScopedShowAll override the screen filter for
    // per-rank diagnostics.
    // =============================================================================
    template <typename... Args> void log(Level lv, Args &&...args)
    {
        if (lv >= Level::Error)
        {
#ifdef OPENCAL_ENABLE_MPI
            auto &mpi = communication::MpiGuard::instance();
            if (mpi.enabled() && mpi.size() > 1)
            {
                kp::io::error("[R", mpi.rank(), "] ", detail::level_prefix(lv),
                              std::forward<Args>(args)...);
            }
            else
#endif
            {
                kp::io::error(detail::level_prefix(lv), std::forward<Args>(args)...);
            }
        }
        else if (lv == Level::Warn)
        {
            kp::io::message(detail::level_prefix(lv), std::forward<Args>(args)...);
            kp::io::logger(detail::level_prefix(lv), std::forward<Args>(args)...);
        }
        else
        {
            kp::io::message(std::forward<Args>(args)...);
            kp::io::logger(std::forward<Args>(args)...);
        }
    }

    // =============================================================================
    // ScopedShowAll — RAII guard that forces screen output on kp::io::message
    // for the current thread, bypassing the master-only check.
    //
    // Works by temporarily disabling switch_only_master on kp::io::message
    // and restoring it on destruction.  Thread-safe only in the sense that
    // the caller should not share log calls across threads during the scope.
    // =============================================================================
    class ScopedShowAll
    {
      public:
        ScopedShowAll()
        {
            prev_ = detail::g_force_message_show;
            detail::g_force_message_show = true;
#ifdef OPENCAL_ENABLE_MPI
            // Temporarily disable master-only so ALL ranks see screen output.
            // init_runtime() always enables it in MPI mode, so we unconditionally
            // disable here and re-enable in the destructor.
            auto &mpi = communication::MpiGuard::instance();
            if (mpi.enabled() && mpi.size() > 1)
            {
                kp::io::message.switch_only_master(false);
            }
#endif
        }
        ~ScopedShowAll()
        {
            detail::g_force_message_show = prev_;
#ifdef OPENCAL_ENABLE_MPI
            // Restore master-only screen filter.
            auto &mpi = communication::MpiGuard::instance();
            if (mpi.enabled() && mpi.size() > 1)
            {
                kp::io::message.switch_only_master(true);
            }
#endif
        }
        ScopedShowAll(const ScopedShowAll &) = delete;
        ScopedShowAll &operator=(const ScopedShowAll &) = delete;

      private:
        bool prev_ = false;
    };

    // =============================================================================
    // Early screen-policy setup — call BEFORE any OPENCAL_INFO / OPENCAL_ERROR.
    // MpiEnvironment constructor invokes this so that `switch_only_master`
    // is active before the first log message.
    //
    // Idempotent; init_runtime() also calls this internally.
    // =============================================================================
    inline void init_screen_policy()
    {
        static bool done = false;
        if (done)
            return;
        done = true;

#ifdef OPENCAL_ENABLE_MPI
        auto &mpi = communication::MpiGuard::instance();
        if (mpi.enabled() && mpi.size() > 1)
        {
            kp::io::message.set_master_checker(
                []() -> bool { return communication::MpiGuard::instance().rank() == 0; });
            kp::io::message.switch_only_master(true);
        }
#endif
    }

    // =============================================================================
    // Unified initialization — wires assert policy + log sinks + bridge.
    // Idempotent: safe to call multiple times.
    //
    // MPI mode (OPENCAL_ENABLE_MPI + size > 1):
    //   - kp::io::logger  → file only, rank 0 only
    //   - kp::io::message → screen only, root-only via switch_only_master
    //   - kp::io::error   → file (rank 0) + screen (all ranks), [Rn] prefix
    // =============================================================================
    inline void init_runtime(const std::string &log_filepath = "opencal_lbm.log",
                             std::size_t max_file_size = 50 * 1024 * 1024,
                             std::size_t max_files = 3)
    {
        static bool is_initialized = false;
        if (is_initialized)
            return;
        is_initialized = true;

        // Ensure screen policy is active (may already be set by early call).
        init_screen_policy();

        // 1. Assert policy (delegates to core/assert_policy.hpp)
        core::init_assert_policy();

        // ── 2. File output: rank 0 only ──────────────────────────────────
        // Only rank 0 writes a log file (industry standard).
        // Non-root ranks output to screen only (errors with [Rn] prefix).
        bool is_rank0 = true;
#ifdef OPENCAL_ENABLE_MPI
        {
            auto &mpi = communication::MpiGuard::instance();
            if (mpi.enabled() && mpi.size() > 1)
            {
                is_rank0 = (mpi.rank() == 0);
            }
        }
#endif

        // kp::io::logger — file only (show_on_screen=false by default).
        kp::io::logger.clear_file_sinks();
        if (is_rank0)
        {
            kp::io::logger.attach_file_sink(log_filepath, true);
            kp::io::logger.configure_file_rotation(max_file_size, max_files);
        }

        // kp::io::message — screen only.  No file sinks.
        kp::io::message.clear_file_sinks();

        // kp::io::error — file + screen.
        kp::io::error.clear_file_sinks();
        if (is_rank0)
        {
            kp::io::error.attach_file_sink(log_filepath, true);
            kp::io::error.configure_file_rotation(max_file_size, max_files);
        }

        // 3. Bridge: assertor failures → OPENCAL_ERROR channel
        core::attach_assert_log_sink([](const std::string &message) { kp::io::error(message); });
        core::set_hot_stability_log_sink([](const std::string &message)
                                         { log(Level::Debug, message); });

        // We can't use OPENCAL_INFO here since it's defined below the macros.
        log(Level::Info, "OpenCAL runtime initialized.", (is_rank0 ? " Log: " + log_filepath : ""));
    }

} // namespace opencal::io

// =============================================================================
// User-configurable log level threshold.
// Defaults to Info (2) — DEBUG and TRACE are compiled out in Release.
// =============================================================================
#ifndef OPENCAL_LOG_LEVEL
#define OPENCAL_LOG_LEVEL 2 // Default: Info and above
#endif

// =============================================================================
// Convenience macros — the ONLY logging API call sites should use.
//
//   OPENCAL_TRACE / OPENCAL_DEBUG  — compiled out when OPENCAL_LOG_LEVEL
//                                    is above their thresholds.
//   OPENCAL_INFO                   — screen: root only;  file: rank 0
//   OPENCAL_INFO_ALL               — screen: ALL ranks;  file: rank 0
//   OPENCAL_WARN                   — screen: root only;  file: rank 0
//   OPENCAL_ERROR / OPENCAL_FATAL  — screen: all ranks;  file: rank 0
//                                    (with [Rn] rank prefix in MPI mode)
// =============================================================================

#if OPENCAL_LOG_LEVEL <= 0
#define OPENCAL_TRACE(...) ::opencal::io::log(::opencal::io::Level::Trace, ##__VA_ARGS__)
#else
#define OPENCAL_TRACE(...) ((void)0)
#endif

#if OPENCAL_LOG_LEVEL <= 1
#define OPENCAL_DEBUG(...) ::opencal::io::log(::opencal::io::Level::Debug, ##__VA_ARGS__)
#else
#define OPENCAL_DEBUG(...) ((void)0)
#endif

#define OPENCAL_INFO(...) ::opencal::io::log(::opencal::io::Level::Info, ##__VA_ARGS__)

/// OPENCAL_INFO_ALL — like OPENCAL_INFO but forces screen output on every
/// MPI rank.  Use sparingly: only for per-rank diagnostics (grid layout,
/// halo summary, etc.) that the user genuinely needs to see on all ranks.
#define OPENCAL_INFO_ALL(...)                                                                      \
    do                                                                                             \
    {                                                                                              \
        ::opencal::io::ScopedShowAll _opencal_scoped_show_all_;                                    \
        ::opencal::io::log(::opencal::io::Level::Info, ##__VA_ARGS__);                             \
    } while (0)

#define OPENCAL_WARN(...) ::opencal::io::log(::opencal::io::Level::Warn, ##__VA_ARGS__)
#define OPENCAL_ERROR(...) ::opencal::io::log(::opencal::io::Level::Error, ##__VA_ARGS__)
#define OPENCAL_FATAL(...) ::opencal::io::log(::opencal::io::Level::Fatal, ##__VA_ARGS__)

// Backward compatibility alias during migration
#define init_lbm_logger(path, ...) ::opencal::io::init_runtime(path, ##__VA_ARGS__)
