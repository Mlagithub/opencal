#pragma once

#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/core/types.hpp>
#include <cmath>
#include <deque>
#include <fstream>
#include <numeric>
#include <string>

namespace opencal::pipeline {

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
 * Only FLUID nodes (via IndexLists) contribute to the energy sum
 * for physical correctness.
 */
class StatisticsConvergenceMonitor : public core::IObserver {
public:
    /// @param macro      MacroView (non-owning)
    /// @param fluid_nodes Span of fluid node indices (from IndexLists)
    /// @param check_interval  Steps between energy evaluations
    /// @param window_size     Number of recent samples in the sliding window
    /// @param tolerance       σ/Ē threshold for convergence
    StatisticsConvergenceMonitor(opencal::representation::pdf::MacroView macro,
                                 core::span<const core::Index> fluid_nodes,
                                 core::Index check_interval = 100,
                                 core::Index window_size = 10,
                                 core::real_t tolerance = 1e-5)
        : macro_(macro), fluid_nodes_(fluid_nodes.begin(), fluid_nodes.end()),
          interval_(check_interval), window_size_(window_size),
          tolerance_(tolerance)
    {}

    bool should_execute(core::Index step) const override {
        return (interval_ > 0 && (step % interval_ == 0)) || (step <= 150);
    }

    void process(core::Index step, int /*parity*/) const override;

    // ── Queries ──────────────────────────────────────────────────────

    bool has_converged() const { return converged_; }
    core::real_t relative_std() const { return rel_std_; }
    core::real_t mean_energy() const { return mean_energy_; }
    core::Index interval() const { return interval_; }

    void enable_csv_output(const std::string& path) { csv_file_.open(path); }

private:
    /// Compute the spatially-averaged kinetic energy over FLUID nodes.
    core::real_t compute_energy() const;

    opencal::representation::pdf::MacroView macro_;
    std::vector<core::Index> fluid_nodes_;
    core::Index interval_;
    core::Index window_size_;
    core::real_t tolerance_;

    mutable std::deque<core::real_t> window_;
    mutable core::real_t rel_std_ = 1.0;
    mutable core::real_t mean_energy_ = 0.0;
    mutable bool converged_ = false;

    mutable std::ofstream csv_file_;
};

} // namespace opencal::pipeline
