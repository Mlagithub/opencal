#pragma once

#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/core/types.hpp>

#include <deque>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace opencal::observers {

/**
 * @brief Convergence monitor based on statistical stationarity of
 *        the total kinetic energy (OpenLB ValueTracer pattern).
 *
 * Instead of comparing velocity fields pointwise across two snapshots,
 * this monitor tracks the relative standard deviation σ(E)/Ē of the
 * spatially-averaged kinetic energy over a sliding window of the last
 * N checks.
 *
 * Convergence criterion:
 *   σ / Ē  <  tolerance
 *
 * where σ is the standard deviation of the energy samples in the
 * window and Ē is their mean.
 *
 * This naturally distinguishes between:
 *   - Steady laminar flow:   E → constant,        σ/Ē → 0      → converged
 *   - Unsteady vortex shedding: E oscillates,       σ/Ē ≈ const → not converged
 *   - Initial transient:     E monotonically grows, σ/Ē large  → not converged
 *
 * The macro state is pulled from a MacroSource, so the same monitor serves
 * the PDF and moment schemes; only fluid nodes contribute to the energy sum.
 */
class StatisticsConvergenceMonitor : public ObserverBase {
public:
    /// @param source    Pulls the current macro view on every check
    /// @param fluid_nodes Span of fluid node indices (empty means all nodes)
    /// @param check_interval  Steps between energy evaluations
    /// @param window_size     Number of recent samples in the sliding window
    /// @param tolerance       σ/Ē threshold for convergence
    StatisticsConvergenceMonitor(MacroSource source,
                                 core::span<const core::Index> fluid_nodes = {},
                                 core::Index check_interval = 100,
                                 core::Index window_size = 10,
                                 core::real_t tolerance = 1e-5,
                                 core::Index warmup_steps = 150)
        : ObserverBase(check_interval), source_(std::move(source)),
          fluid_nodes_(fluid_nodes.begin(), fluid_nodes.end()),
          window_size_(window_size), tolerance_(tolerance),
          warmup_steps_(warmup_steps)
    {}

    /// Sample on the interval; before the window is full, sample every step so
    /// the statistic becomes available early instead of after
    /// interval × window_size steps.
    bool should_execute(core::Index step) const override {
        if (interval_ > 0 && step % interval_ == 0)
            return true;
        return window_.size() < static_cast<std::size_t>(window_size_);
    }

    void process(core::Index step, int /*parity*/) const override;

    // ── Queries ──────────────────────────────────────────────────────

    bool has_converged() const { return converged_; }
    core::real_t relative_std() const { return rel_std_; }
    core::real_t mean_energy() const { return mean_energy_; }

    /// Samples are still collected during warmup, but no verdict is published
    /// before it: the initial transient must not be mistaken for stationarity.
    void set_warmup_steps(core::Index steps) { warmup_steps_ = steps; }

    void enable_csv_output(const std::string& path) { csv_file_.open(path); }

private:
    MacroSource source_;
    std::vector<core::Index> fluid_nodes_;
    core::Index window_size_;
    core::real_t tolerance_;
    core::Index warmup_steps_;

    mutable std::deque<core::real_t> window_;
    mutable core::real_t rel_std_ = 1.0;
    mutable core::real_t mean_energy_ = 0.0;
    mutable bool converged_ = false;

    mutable std::ofstream csv_file_;
};

} // namespace opencal::observers
