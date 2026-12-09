#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/io/logger.hpp>

namespace opencal::observers {

void ConvergenceMonitor::process(core::Index step, int /*parity*/) const {
    if (step % interval_ != 0) return;

    // Warmup: update snapshot but skip residual computation.
    if (step < warmup_steps_) {
        snapshot_velocity(prev_u_.data());
        return;
    }

    core::real_t max_diff = 0.0;
    core::real_t max_vel  = 1e-12;
    bool has_nan = false;

    const core::Index N = macro_.num_nodes();

    for (core::Index i = 0; i < N; ++i) {
        core::real_t ux = macro_.ux(i);
        core::real_t uy = macro_.uy(i);
        core::real_t uz = (dim_ >= 3) ? macro_.uz(i) : 0.0;

        // Early NaN detection: NaN comparisons always return false, so the
        // post-loop isnan() checks on max_vel/max_diff are unreliable.
        // Detect NaN on the raw velocity components before any arithmetic.
        if (std::isnan(ux) || std::isnan(uy) || (dim_ >= 3 && std::isnan(uz))) {
            has_nan = true;
        }

        core::real_t vel_sq = ux*ux + uy*uy;
        if (dim_ >= 3) vel_sq += uz*uz;
        core::real_t vel_norm = std::sqrt(vel_sq);
        if (vel_norm > max_vel) max_vel = vel_norm;

        core::real_t dux = ux - prev_u_[i];
        core::real_t duy = uy - prev_u_[static_cast<size_t>(N) + i];
        core::real_t duz = (dim_ >= 3)
            ? uz - prev_u_[static_cast<size_t>(2) * N + i] : 0.0;

        core::real_t diff_sq = dux*dux + duy*duy;
        if (dim_ >= 3) diff_sq += duz*duz;
        core::real_t diff = std::sqrt(diff_sq);
        if (diff > max_diff) max_diff = diff;

        prev_u_[i] = ux;
        prev_u_[static_cast<size_t>(N) + i] = uy;
        if (dim_ >= 3) prev_u_[static_cast<size_t>(2) * N + i] = uz;
    }

    // ── Global reduction ──────────────────────────────────────────────
    // Each rank computes max_diff / max_vel over its local subdomain.
    // Reduce to global maxima so that the residual and convergence
    // decision are identical on every MPI rank.
    core::real_t global_max_diff = communication::global_max(max_diff);
    core::real_t global_max_vel  = communication::global_max(max_vel);
    bool global_has_nan = communication::global_lor(has_nan);

    residual_ = global_max_diff / global_max_vel;
    last_raw_diff_ = global_max_diff;

    OPENCAL_INFO("Step ", static_cast<long long>(step),
                 "  residual=", static_cast<double>(residual_));

    if (csv_file_.is_open())
    {
        csv_file_ << step << "," << static_cast<double>(residual_) << "\n";
        csv_file_.flush();
    }

    if (global_has_nan ||
        std::isnan(global_max_vel) || std::isinf(global_max_vel) ||
        std::isnan(global_max_diff) || std::isinf(global_max_diff) ||
        global_max_vel > 100.0) {
        diverged_ = true;
        converged_ = false;
        below_streak_ = 0;
        peak_residual_ = 0.0;
        return;
    }

    if (mode_ == Mode::Absolute) {
        converged_ = (residual_ < tolerance_);
    } else {
        if (residual_ > peak_residual_) peak_residual_ = residual_;

        if (residual_ < factor_ * peak_residual_)
            below_streak_++;
        else
            below_streak_ = 0;

        converged_ = (static_cast<int>(below_streak_) >= consecutive_checks_);
    }
    last_residual_ = residual_;
}

void ConvergenceMonitor::snapshot_velocity(core::real_t* buf) const {
    const core::Index N = macro_.num_nodes();
    for (core::Index i = 0; i < N; ++i) {
        buf[i] = macro_.ux(i);
        buf[static_cast<size_t>(N) + i] = macro_.uy(i);
        if (dim_ >= 3) buf[static_cast<size_t>(2) * N + i] = macro_.uz(i);
    }
}

} // namespace opencal::observers
