#pragma once
// ============================================================================
//  run_status.hpp — terminal run state helpers
// ============================================================================
//
//  RunStatus itself lives in core/enums.hpp next to StopReason.  This header
//  adds the two cold-path translations every caller needs: the process exit
//  code a CLI returns for a terminal state, and the mapping from an exception
//  escaping the facade to the terminal state it represents.

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/enums.hpp>

#include <stdexcept>
#include <string>

namespace opencal
{
    /// Failure of a device kernel launch or a device runtime call.
    ///
    /// Kept distinct from generic runtime errors so a run that fails inside a
    /// backend reports DeviceError instead of an unclassified input failure.
    class DeviceError : public std::runtime_error
    {
      public:
        explicit DeviceError(const std::string &message) : std::runtime_error(message)
        {
        }
    };

    /// Process exit code for a terminal run state.
    ///
    /// Success is 0.  InvalidInput stays 1 because configuration-rejection
    /// checks already rely on that code; every other failure gets its own value
    /// so a batch runner can tell a diverged run from an I/O failure.
    inline int exit_code(RunStatus status)
    {
        switch (status)
        {
        case RunStatus::Completed:
        case RunStatus::Converged:
            return 0;
        case RunStatus::InvalidInput:
            return 1;
        case RunStatus::Diverged:
            return 2;
        case RunStatus::StepRejected:
            return 3;
        case RunStatus::DeviceError:
            return 4;
        case RunStatus::IoError:
            return 5;
        case RunStatus::Cancelled:
            return 6;
        }
        return 1;
    }

    inline bool succeeded(RunStatus status)
    {
        return exit_code(status) == 0;
    }

    /// Map an exception escaping the facade onto a terminal state.
    ///
    /// I/O failures and device failures are recognised explicitly; anything
    /// else is treated as InvalidInput so an unclassified failure never looks
    /// like a completed run.
    inline RunStatus classify_exception(const std::exception &error)
    {
        if (dynamic_cast<const DeviceError *>(&error) != nullptr ||
            dynamic_cast<const MemoryAllocationFailed *>(&error) != nullptr)
            return RunStatus::DeviceError;
        if (dynamic_cast<const FileWriteError *>(&error) != nullptr ||
            dynamic_cast<const FileReadError *>(&error) != nullptr ||
            dynamic_cast<const IOError *>(&error) != nullptr ||
            dynamic_cast<const DiskFull *>(&error) != nullptr ||
            dynamic_cast<const LogFileOpenFailed *>(&error) != nullptr ||
            dynamic_cast<const LogWriteError *>(&error) != nullptr ||
            dynamic_cast<const SinkAttachFailed *>(&error) != nullptr ||
            dynamic_cast<const PermissionDenied *>(&error) != nullptr)
            return RunStatus::IoError;
        return RunStatus::InvalidInput;
    }

} // namespace opencal
