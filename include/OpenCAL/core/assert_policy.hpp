#pragma once

#include <assertor/assertor.h>

#include <functional>
#include <string>

namespace opencal
{
    // Assertor macro dependencies - injected to allow unqualified macro usage
    using kp::Assertor::ChecksumMismatch;
    using kp::Assertor::ConfigMissingKey;
    using kp::Assertor::ConfigParseError;
    using kp::Assertor::ConfigValidationFailed;
    using kp::Assertor::ConnectionFailed;
    using kp::Assertor::CycleDetected;
    using kp::Assertor::DeadlockDetected;
    using kp::Assertor::DimensionMismatch;
    using kp::Assertor::DiskFull;
    using kp::Assertor::DivideByZero;
    using kp::Assertor::EmptyContainerAccess;
    using kp::Assertor::FeatureUnavailable;
    using kp::Assertor::FileNotFound;
    using kp::Assertor::FileReadError;
    using kp::Assertor::FileWriteError;
    using kp::Assertor::FormatError;
    using kp::Assertor::handle_exception_condition;
    using kp::Assertor::HandleInvalid;
    using kp::Assertor::IllegalState;
    using kp::Assertor::InvalidEnvVar;
    using kp::Assertor::InvariantViolated;
    using kp::Assertor::IOError;
    using kp::Assertor::IteratorInvalid;
    using kp::Assertor::IteratorRangeInvalid;
    using kp::Assertor::KeyNotFound;
    using kp::Assertor::LengthExceeded;
    using kp::Assertor::LogFileOpenFailed;
    using kp::Assertor::LoggingError;
    using kp::Assertor::LogWriteError;
    using kp::Assertor::make_exception_with_context;
    using kp::Assertor::MemoryAllocationFailed;
    using kp::Assertor::MissingEnvVar;
    using kp::Assertor::MutexLockFailed;
    using kp::Assertor::NaNDetected;
    using kp::Assertor::NotComparable;
    using kp::Assertor::NotSorted;
    using kp::Assertor::OrderViolation;
    using kp::Assertor::OutOfMemory;
    using kp::Assertor::Overflow;
    using kp::Assertor::ParseError;
    using kp::Assertor::PathNotFound;
    using kp::Assertor::PermissionDenied;
    using kp::Assertor::PolicyViolation;
    using kp::Assertor::PostconditionFailed;
    using kp::Assertor::PrecisionLoss;
    using kp::Assertor::ProtocolError;
    using kp::Assertor::RaceDetected;
    using kp::Assertor::RequestTimeout;
    using kp::Assertor::ResourceExhausted;
    using kp::Assertor::ScalarCompareFailed;
    using kp::Assertor::ScalarNotFinite;
    using kp::Assertor::ScalarOutOfRange;
    using kp::Assertor::SinkAttachFailed;
    using kp::Assertor::SizeMismatch;
    using kp::Assertor::SocketError;
    using kp::Assertor::SourceLocation;
    using kp::Assertor::ThreadError;
    using kp::Assertor::Timeout;
    using kp::Assertor::TopologyError;
    using kp::Assertor::TypeMismatch;
    using kp::Assertor::Underflow;
    using kp::Assertor::UnreachableCode;
    using kp::Assertor::VersionMismatch;
} // namespace opencal

namespace opencal::core
{

    // =============================================================================
    // Policy configuration — thin wrappers over kp::Assertor
    // (Item 9 的 init_runtime() 负责调用这些函数完成初始化)
    // =============================================================================

    /// Initialize assertion subsystem.
    /// MUST be called once before any assert macro is hit.
    /// Sets policy to Throw — all cold-path assertion failures throw exceptions.
    /// This is the ONLY safe default: assertions like ASSERT_INDEX_IN and
    /// ASSERT_FILE_OPENED guard against UB (segfault, null deref); downgrading
    /// them to LogOnly would let the program proceed past a corrupted state.
    inline void init_assert_policy()
    {
        kp::Assertor::set_default_policy(kp::Assertor::FailurePolicy::Throw);
        kp::Assertor::set_logging_enabled(true);
    }

    /// Toggle assertion behavior between Throw and Abort.
    ///
    /// BOTH options halt execution on failure — the choice is whether to
    /// unwind via C++ exceptions (Throw, default) or terminate immediately
    /// (Abort, for environments where exceptions are disabled).
    ///
    /// IMPORTANT: This does NOT expose LogOnly.  LogOnly is intentionally
    /// absent from the public API because it allows execution to continue
    /// past failed preconditions (index out of bounds, null file handle,
    /// etc.), which leads to segfaults or silent data corruption.
    inline void set_assert_throw(bool enable)
    {
        kp::Assertor::set_default_policy(enable ? kp::Assertor::FailurePolicy::Throw
                                                : kp::Assertor::FailurePolicy::Abort);
    }

    /// [DEBUG ONLY] Switch to LogOnly mode for collecting assertion failures
    /// without stopping.  Use EXCLUSIVELY in controlled debugging sessions
    /// where you understand that continuing past a failed ASSERT_INDEX_IN
    /// will cause undefined behavior.
    inline void set_assert_logonly_dangerous()
    {
        kp::Assertor::set_default_policy(kp::Assertor::FailurePolicy::LogOnly);
    }

    /// Bridge: route assertion failure messages into the application log.
    /// Called by io::init_runtime() to connect assertor → OPENCAL_ERROR.
    inline void attach_assert_log_sink(std::function<void(const std::string &)> sink)
    {
        kp::Assertor::attach_log_sink(std::move(sink));
    }

} // namespace opencal::core

using kp::Assertor::FileOpenFailed;
using kp::Assertor::IndexOutOfRange;
using kp::Assertor::InvalidArgument;
using kp::Assertor::PreconditionFailed;
