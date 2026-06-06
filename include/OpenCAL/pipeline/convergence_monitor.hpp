#pragma once

#include <OpenCAL/core/interfaces/IObserver.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <cmath>
#include <vector>
#include <cstdio>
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
    ConvergenceMonitor(domain::MacroView macro,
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

    void process(core::Index step, int /*parity*/) const override {
        if (step % interval_ != 0) return;

        // Warmup: update snapshot but skip residual computation.
        // This avoids the stationary→startup spike (denominator ~epsilon)
        // from polluting the peak estimate in Trend mode.
        if (step < warmup_steps_) {
            snapshot_velocity(prev_u_.data());
            return;
        }

        core::real_t max_diff = 0.0;
        core::real_t max_vel  = 1e-12;  // floor to avoid division by zero

        const core::Index N = macro_.num_nodes();

        for (core::Index i = 0; i < N; ++i) {
            // Read current velocity (scalar components, no Vector allocation)
            core::real_t ux = macro_.ux(i);
            core::real_t uy = macro_.uy(i);
            core::real_t uz = (dim_ >= 3) ? macro_.uz(i) : 0.0;

            // Current velocity L2 norm
            core::real_t vel_sq = ux*ux + uy*uy;
            if (dim_ >= 3) vel_sq += uz*uz;
            core::real_t vel_norm = std::sqrt(vel_sq);
            if (vel_norm > max_vel) max_vel = vel_norm;

            // Difference from previous snapshot (stride steps ago)
            core::real_t dux = ux - prev_u_[i];
            core::real_t duy = uy - prev_u_[static_cast<size_t>(N) + i];
            core::real_t duz = (dim_ >= 3)
                ? uz - prev_u_[static_cast<size_t>(2) * N + i] : 0.0;

            core::real_t diff_sq = dux*dux + duy*duy;
            if (dim_ >= 3) diff_sq += duz*duz;
            core::real_t diff = std::sqrt(diff_sq);
            if (diff > max_diff) max_diff = diff;

            // Update snapshot
            prev_u_[i] = ux;
            prev_u_[static_cast<size_t>(N) + i] = uy;
            if (dim_ >= 3) prev_u_[static_cast<size_t>(2) * N + i] = uz;
        }

        residual_ = max_diff / max_vel;
        last_raw_diff_ = max_diff;

        // ---- Divergence guard: detect NaN, Inf, or unrealistic velocities ----
        // LBM velocities must stay well below lattice sound speed cs ≈ 0.577.
        // A velocity > 100 or NaN/Inf indicates numerical blowup.
        // In that case, reset all convergence state — we must not falsely
        // declare convergence on a garbage field.
        if (std::isnan(max_vel) || std::isinf(max_vel) ||
            std::isnan(max_diff) || std::isinf(max_diff) ||
            max_vel > 100.0) {
            diverged_ = true;
            converged_ = false;
            below_streak_ = 0;
            peak_residual_ = 0.0;
            // Still update the snapshot so we don't re-detect on the next check
            return;
        }

        // Convergence decision
        if (mode_ == Mode::Absolute) {
            converged_ = (residual_ < tolerance_);
        } else {
            // Trend mode: peak is tracked from the first post-warmup check.
            // Convergence is declared when the residual stays below
            // factor × peak for consecutive_checks_ consecutive checks.
            // This is more robust than strict monotonicity, which resets
            // on plateaus or minor numerical oscillations.
            if (residual_ > peak_residual_) peak_residual_ = residual_;

            if (residual_ < factor_ * peak_residual_)
                below_streak_++;
            else
                below_streak_ = 0;

            converged_ = (static_cast<int>(below_streak_) >= consecutive_checks_);
        }
        last_residual_ = residual_;
    }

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

private:
    /// Write current velocity field into the flat buffer.
    void snapshot_velocity(core::real_t* buf) const {
        const core::Index N = macro_.num_nodes();
        for (core::Index i = 0; i < N; ++i) {
            buf[i] = macro_.ux(i);
            buf[static_cast<size_t>(N) + i] = macro_.uy(i);
            if (dim_ >= 3) buf[static_cast<size_t>(2) * N + i] = macro_.uz(i);
        }
    }

    domain::MacroView macro_;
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
};

} // namespace opencal::pipeline
