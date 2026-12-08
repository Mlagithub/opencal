#pragma once

#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>
#include <limits>

namespace opencal::pipeline {

/**
 * @brief Periodic Observer that checks steady-state convergence of the
 *        macroscopic velocity field.
 *
 * Computes the normalized residual:
 *   residual = max_i |u_i^n - u_i^{n-k}|_2 / max( max_i |u_i^n|_2, epsilon )
 *
 * where k is the stride (default 2 to compare same-parity steps).
 *
 * The residual is unitless and scale-independent, enabling cross-simulation
 * comparison.  This class is non-template — it holds a MacroView directly
 * (which is already lightweight and lattice-independent).
 *
 * Two convergence modes:
 *   Absolute — residual < tolerance
 *   Trend    — residual dropped to factor × peak, with consecutive decreases
 *
 * Warmup steps (default 200) skip the initial transient to avoid the
 * stationary-startup spike from polluting the peak estimate.
 *
 * Storage: maintains a flat std::vector<real_t> of size dim * num_nodes
 * for the previous velocity snapshot.
 */
class ConvergenceMonitor : public core::IObserver {
public:
    enum class Mode { Absolute, Trend };

    /// @param macro      MacroView (non-owning, zero-copy construct)
    /// @param dim        Velocity dimension (2 or 3) — which components to check
    /// @param interval   Check convergence every N steps
    /// @param tolerance  Normalized residual threshold for convergence
    /// @param stride     Compare u^n with u^{n-stride} (2 = same parity)
    ConvergenceMonitor(opencal::representation::pdf::MacroView macro,
                       int dim,
                       core::Index interval = 100,
                       core::real_t tolerance = 1e-6)
        : macro_(macro), dim_(dim),
          interval_(interval), tolerance_(tolerance)
    {
        prev_u_.resize(static_cast<size_t>(dim_) * macro_.num_nodes(), 0.0);
        // Initialize snapshot to current velocity field to avoid false
        // spike on the very first comparison.
        snapshot_velocity(prev_u_.data());
    }

    void process(core::Index step, int /*parity*/) const override;

    // ---- Queries ----

    /// Whether the last check found the field converged.
    bool has_converged() const { return converged_; }

    /// Whether numerical blowup (NaN, Inf, or velocity > 100) was detected.
    bool has_diverged() const { return diverged_; }

    /// The normalized residual from the last check (unitless).
    core::real_t residual() const { return residual_; }

    /// The absolute max velocity difference from the last check (for diagnostics).
    core::real_t last_raw_diff() const { return last_raw_diff_; }

    /// Interval at which convergence is checked.
    core::Index interval() const { return interval_; }

    // ---- Mode configuration ----

    /// Enable trend detection mode.
    /// @param factor   Exit when residual < factor × peak (e.g., 0.1 = 90% decay)
    /// @param consecutive_checks  Number of consecutive decreases required
    /// @param warmup_steps  Steps to skip before tracking residual
    void enable_trend_mode(core::real_t factor = 0.1,
                           int consecutive_checks = 3,
                           core::Index warmup_steps = 200) {
        mode_ = Mode::Trend;
        factor_ = factor;
        consecutive_checks_ = consecutive_checks;
        warmup_steps_ = warmup_steps;
    }

    /// Set the warmup step count (even in Absolute mode, initial transients
    /// should be skipped).
    void set_warmup_steps(core::Index steps) { warmup_steps_ = steps; }

    /// Enable CSV output: writes "step,residual" at each check interval.
    void set_csv_output(const std::string& path) {
        // Open now (not in process) to get an early error if the path is bad.
        csv_file_.open(path);
    }

private:
    /// Write current velocity field into the flat buffer.
    void snapshot_velocity(core::real_t* buf) const;

    opencal::representation::pdf::MacroView macro_;
    int dim_;
    core::Index interval_;
    core::real_t tolerance_;

    mutable std::vector<core::real_t> prev_u_;   // dim * num_nodes, flat
    mutable core::real_t residual_ = 1.0;
    mutable core::real_t last_residual_ = 1.0;
    mutable core::real_t last_raw_diff_ = 0.0;
    mutable bool converged_ = false;
    mutable bool diverged_ = false;

    // Trend mode state
    Mode mode_ = Mode::Absolute;
    core::real_t factor_ = 0.1;
    int consecutive_checks_ = 3;
    core::Index warmup_steps_ = 200;
    mutable core::real_t peak_residual_ = 0.0;
    mutable int below_streak_ = 0;

    // CSV output (optional)
    mutable std::ofstream csv_file_;
};

} // namespace opencal::pipeline
