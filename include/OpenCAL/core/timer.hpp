#pragma once

#include <chrono>
#include <cstdint>

namespace opencal::core
{

    /**
     * @brief Generic high-resolution monotonic stopwatch.
     *
     * Single-responsibility: measures wall-clock time only.  All domain-specific
     * logic (MLUPS computation, log formatting, per-phase accumulation) lives in
     * higher-level components such as pipeline::SimulationTimer and
     * pipeline::PerformanceRegistry.
     *
     * Uses std::chrono::steady_clock — monotonic, unaffected by system clock
     * adjustments, suitable for interval measurement.
     */
    class Timer
    {
      public:
        /// Construct and start timing immediately.
        Timer() : t0_(std::chrono::steady_clock::now())
        {
        }

        /// (Re)start the timer.
        void start()
        {
            t0_ = std::chrono::steady_clock::now();
        }

        /// Elapsed wall-clock time in seconds since construction or last start().
        double elapsed_seconds() const
        {
            auto now = std::chrono::steady_clock::now();
            return std::chrono::duration<double>(now - t0_).count();
        }

        /// Elapsed wall-clock time in nanoseconds.
        uint64_t elapsed_ns() const
        {
            auto now = std::chrono::steady_clock::now();
            return static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(now - t0_).count());
        }

      private:
        std::chrono::steady_clock::time_point t0_;
    };

} // namespace opencal::core
