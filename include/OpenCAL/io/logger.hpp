#pragma once

#include <logstream/log_stream.h>
#include <assertor/assertor.h>
#include <string>

namespace opencal::lbm::io {

/**
 * @brief Initialize the global LBM logging and exception handling framework.
 *
 * This connects the Assertor's exception pipeline to LogStream's async write buffer,
 * ensuring all severe assertion failures and stack traces are logged before throwing.
 */
inline void init_lbm_logger(const std::string& log_filepath = "opencal_lbm.log",
                            std::size_t max_file_size = 50 * 1024 * 1024,
                            std::size_t max_files = 3) {
    // 1. Configure LogStream file rotation
    kp::io::message.attach_file_sink(log_filepath, true);
    kp::io::message.configure_file_rotation(max_file_size, max_files);
    
    kp::io::error.attach_file_sink(log_filepath, true);
    kp::io::error.configure_file_rotation(max_file_size, max_files);

    // 2. Configure Assertor policy
    // We want the LBM solver to throw exceptions rather than silently aborting
    // so we can catch them in the main simulation loop and dump the state.
    kp::Assertor::set_default_policy(kp::Assertor::FailurePolicy::Throw);
    kp::Assertor::set_logging_enabled(true);

    // 3. Connect Assertor output to LogStream error sink
    kp::Assertor::attach_log_sink([](const std::string& msg) {
        kp::io::error(msg);
    });

    kp::io::message("OpenCAL LBM Logger initialized. File:", log_filepath);
}

} // namespace opencal::lbm::io

// Safety guard macros have been extracted to core/safety_guards.hpp
// (Constraint A: hot-path headers must not depend on io/).
// Include the new location for backward compatibility during migration.
#include <OpenCAL/core/safety_guards.hpp>
