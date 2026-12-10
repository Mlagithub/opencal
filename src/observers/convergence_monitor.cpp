#include <OpenCAL/observers/convergence_monitor.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

namespace opencal::observers {

namespace {
constexpr core::real_t kVelocityDivergenceLimit = 100.0;
constexpr core::real_t kNormFloor = 1e-30;
constexpr core::real_t kScaleFloor = 1e-12;
} // namespace

void ConvergenceMonitor::set_csv_output(const std::string& path) {
    csv_file_.open(path);
    if (csv_file_.is_open())
        csv_file_ << "Step,ResidualL2,ResidualLinf,MaxVelocity\n";
}

void ConvergenceMonitor::snapshot_velocity(
    const domain::MacroFieldView& view,
    core::real_t* buf, std::size_t count) const {
    for (std::size_t i = 0; i < count; ++i) {
        const core::Index n = fluid_nodes_.empty()
                                  ? static_cast<core::Index>(i)
                                  : fluid_nodes_[i];
        buf[3 * i + 0] = view.ux(n);
        buf[3 * i + 1] = view.uy(n);
        buf[3 * i + 2] = view.uz(n);
    }
}

void ConvergenceMonitor::process(core::Index step, int /*parity*/) const {
    // Only check at the configured interval; the driver may call every step.
    if (interval_ == 0 || step % interval_ != 0)
        return;

    const auto view = source_ ? source_() : std::nullopt;
    if (!view)
        return;

    const std::size_t count = fluid_nodes_.empty()
                                  ? static_cast<std::size_t>(view->num_nodes())
                                  : fluid_nodes_.size();
    if (count == 0)
        return;

    // First sample (or a shape change) only establishes the reference.
    if (prev_u_.size() != 3 * count) {
        prev_u_.assign(3 * count, core::real_t{0});
        snapshot_velocity(*view, prev_u_.data(), count);
        return;
    }

    // Warmup only suppresses the verdict below; residual sampling, logging and
    // CSV output keep running from the first comparable sample.

    core::real_t diff_sq = 0;
    core::real_t vel_sq = 0;
    core::real_t max_diff = 0;
    core::real_t max_vel = 0;
    bool nan_detected = false;

    for (std::size_t i = 0; i < count; ++i) {
        const core::Index n = fluid_nodes_.empty()
                                  ? static_cast<core::Index>(i)
                                  : fluid_nodes_[i];
        const core::real_t ux = view->ux(n);
        const core::real_t uy = view->uy(n);
        const core::real_t uz = view->uz(n);
        if (std::isnan(ux) || std::isnan(uy) || std::isnan(uz))
            nan_detected = true;

        const core::real_t dux = ux - prev_u_[3 * i + 0];
        const core::real_t duy = uy - prev_u_[3 * i + 1];
        const core::real_t duz = uz - prev_u_[3 * i + 2];

        const core::real_t d2 = dux * dux + duy * duy + duz * duz;
        const core::real_t v2 = ux * ux + uy * uy + uz * uz;
        diff_sq += d2;
        vel_sq += v2;
        max_diff = std::max(max_diff, std::sqrt(d2));
        max_vel = std::max(max_vel, std::sqrt(v2));

        prev_u_[3 * i + 0] = ux;
        prev_u_[3 * i + 1] = uy;
        prev_u_[3 * i + 2] = uz;
    }

    const core::real_t g_diff_sq = communication::global_sum(diff_sq);
    const core::real_t g_vel_sq = communication::global_sum(vel_sq);
    const core::real_t g_max_diff = communication::global_max(max_diff);
    const core::real_t g_max_vel = communication::global_max(max_vel);
    const bool g_nan = communication::global_lor(nan_detected);

    residual_ = std::sqrt(g_diff_sq / std::max(g_vel_sq, kNormFloor));
    residual_linf_ = g_max_diff / std::max(g_max_vel, kScaleFloor);
    last_raw_diff_ = g_max_diff;

    if (g_nan || !std::isfinite(residual_) || !std::isfinite(residual_linf_) ||
        g_max_vel > kVelocityDivergenceLimit) {
        diverged_ = true;
        OPENCAL_WARN("ConvergenceMonitor: divergence detected at step ", step,
                     "  residual=", residual_, "  max_vel=", g_max_vel);
        return;
    }

    const core::real_t res = residual_;

    if (step > warmup_steps_) {
        switch (mode_) {
        case Mode::Absolute:
            converged_ = res < tolerance_;
            break;
        case Mode::Trend:
            peak_residual_ = std::max(peak_residual_, res);
            if (res < last_residual_)
                ++below_streak_;
            else
                below_streak_ = 0;
            last_residual_ = res;
            if (below_streak_ >= consecutive_checks_ &&
                res < factor_ * peak_residual_)
                converged_ = true;
            break;
        }
    } else {
        converged_ = false;
    }

    OPENCAL_INFO("Step ", step, "  residual=", res, " (L2)  linf=",
                 residual_linf_);

    if (csv_file_.is_open())
        csv_file_ << step << ',' << res << ',' << residual_linf_ << ','
                  << g_max_vel << '\n';
}

} // namespace opencal::observers
