#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <logstream/log_stream.h>
#include <string>
#include <utility>

namespace opencal::io {

// =============================================================================
// Log level
//
// Convention follows spdlog / glog / Python logging:
//   Trace < Debug < Info < Warn < Error < Fatal
// Lower numeric value = more verbose.
// =============================================================================
enum class Level { Trace = 0, Debug = 1, Info = 2, Warn = 3, Error = 4, Fatal = 5 };

namespace detail {
inline const char* level_prefix(Level lv) {
    switch (lv) {
        case Level::Trace: return "[TRACE] ";
        case Level::Debug: return "[DEBUG] ";
        case Level::Info:  return "[INFO]  ";
        case Level::Warn:  return "[WARN]  ";
        case Level::Error: return "[ERROR] ";
        case Level::Fatal: return "[FATAL] ";
    }
    return "";
}
} // namespace detail

// =============================================================================
// Core log function — the ONLY place kp::io is referenced for output.
// =============================================================================
template <typename... Args>
void log(Level lv, Args&&... args) {
    if (lv >= Level::Error) {
        kp::io::error(detail::level_prefix(lv), std::forward<Args>(args)...);
    } else if (lv == Level::Warn) {
        kp::io::message(detail::level_prefix(lv), std::forward<Args>(args)...);
    } else {
        kp::io::message(std::forward<Args>(args)...);
    }
}

// =============================================================================
// Unified initialization — wires assert policy + log sinks + bridge.
// Idempotent: safe to call multiple times.
// =============================================================================
inline void init_runtime(const std::string& log_filepath = "opencal_lbm.log",
                         std::size_t max_file_size = 50 * 1024 * 1024,
                         std::size_t max_files = 3) {
    static bool is_initialized = false;
    if (is_initialized) return;
    is_initialized = true;

    // 1. Assert policy (delegates to core/assert_policy.hpp)
    core::init_assert_policy();

    // 2. Log file rotation
    kp::io::message.clear_file_sinks();
    kp::io::message.attach_file_sink(log_filepath, true);
    kp::io::message.configure_file_rotation(max_file_size, max_files);
    kp::io::error.clear_file_sinks();
    kp::io::error.attach_file_sink(log_filepath, true);
    kp::io::error.configure_file_rotation(max_file_size, max_files);

    // 3. Bridge: assertor failures → OPENCAL_ERROR channel
    core::attach_assert_log_sink([](const std::string& msg) {
        kp::io::error(msg);
    });

    // We can't easily use OPENCAL_INFO here if OPENCAL_INFO is defined below,
    // so we call log directly.
    log(Level::Info, "OpenCAL runtime initialized. Log:", log_filepath);
}

} // namespace opencal::io

// =============================================================================
// User-configurable log level threshold.
// Defaults to Info (2) — DEBUG and TRACE are compiled out in Release.
// =============================================================================
#ifndef OPENCAL_LOG_LEVEL
#  define OPENCAL_LOG_LEVEL 2   // Default: Info and above
#endif

// =============================================================================
// Convenience macros — the ONLY logging API call sites should use.
// =============================================================================

#if OPENCAL_LOG_LEVEL <= 0
#  define OPENCAL_TRACE(...) ::opencal::io::log(::opencal::io::Level::Trace, ##__VA_ARGS__)
#else
#  define OPENCAL_TRACE(...) ((void)0)
#endif

#if OPENCAL_LOG_LEVEL <= 1
#  define OPENCAL_DEBUG(...) ::opencal::io::log(::opencal::io::Level::Debug, ##__VA_ARGS__)
#else
#  define OPENCAL_DEBUG(...) ((void)0)
#endif

#define OPENCAL_INFO(...)  ::opencal::io::log(::opencal::io::Level::Info,  ##__VA_ARGS__)
#define OPENCAL_WARN(...)  ::opencal::io::log(::opencal::io::Level::Warn,  ##__VA_ARGS__)
#define OPENCAL_ERROR(...) ::opencal::io::log(::opencal::io::Level::Error, ##__VA_ARGS__)
#define OPENCAL_FATAL(...) ::opencal::io::log(::opencal::io::Level::Fatal, ##__VA_ARGS__)

// Backward compatibility alias during migration
#define init_lbm_logger(path, ...) ::opencal::io::init_runtime(path, ##__VA_ARGS__)
