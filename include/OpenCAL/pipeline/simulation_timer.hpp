#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/timer.hpp>
#include <OpenCAL/io/logger.hpp>

#include <iomanip>
#include <sstream>

namespace opencal::pipeline {

/**
 * @brief Always-on wall-clock timer for the simulation session.
 *
 * Composes core::Timer (clock measurement) with LBM-domain logic
 * (MLUPS computation and log formatting).  No compile-time gate —
 * reports total wall time regardless of OPENCAL_ENABLE_PERFORMANCE.
 */
class SimulationTimer {
public:
    SimulationTimer() = default;

    /// Record the start time (called automatically by SimulationBuilder::build).
    void start() { timer_.start(); }

    /// Elapsed wall-clock time in seconds since start().
    double elapsed_seconds() const { return timer_.elapsed_seconds(); }

    /**
     * @brief Print an end-of-simulation summary to the log.
     *
     * @param num_nodes  Total lattice nodes (active).
     * @param steps      Total time steps executed.
     */
    void report(core::Index num_nodes, core::Index steps) const {
        double wall_s = timer_.elapsed_seconds();
        double mlups = (wall_s > 0.0)
            ? static_cast<double>(num_nodes) * static_cast<double>(steps) * 1e-6 / wall_s
            : 0.0;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << wall_s << "s"
            << ", MLUPS: " << std::setprecision(1) << mlups
            << ", steps: " << static_cast<long long>(steps);

        OPENCAL_INFO("=== Simulation finished: ", oss.str(), " ===");
    }

private:
    core::Timer timer_;
};

} // namespace opencal::pipeline
