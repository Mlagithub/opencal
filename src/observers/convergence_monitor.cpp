#include <OpenCAL/observers/convergence_monitor.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/block_sampling.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace opencal::observers {

ConvergenceMonitor::ConvergenceMonitor(std::vector<SampleTarget> samples,
                                       core::Index interval,
                                       core::real_t tolerance)
    : ObserverBase(interval), samples_(std::move(samples)),
      tolerance_(tolerance)
{
}

ConvergenceMonitor::~ConvergenceMonitor() = default;

namespace {
constexpr core::real_t kVelocityDivergenceLimit = 100.0;
constexpr core::real_t kNormFloor = 1e-30;
constexpr core::real_t kScaleFloor = 1e-12;

// 打包数组里的槽位：同一算子的量在一次 Allreduce 里一起归约。
constexpr std::size_t kSumDiffSq = 0;
constexpr std::size_t kSumVelSq = 1;
constexpr std::size_t kSumNan = 2;
constexpr std::size_t kMaxDiff = 0;
constexpr std::size_t kMaxVel = 1;
} // namespace

void ConvergenceMonitor::set_csv_output(const std::string& path) {
    csv_file_.open(path);
    if (csv_file_.is_open())
        csv_file_ << "Step,ResidualL2,ResidualLinf,MaxVelocity\n";
}

std::optional<std::vector<domain::MacroFieldView>>
ConvergenceMonitor::sample_views() const
{
    std::vector<domain::MacroFieldView> views;
    views.reserve(samples_.size());
    for (const auto& sample : samples_) {
        const auto view = live_macro(sample);
        if (!view)
            return std::nullopt;
        views.push_back(*view);
    }
    return views;
}

std::size_t ConvergenceMonitor::sampled_count(
    const SampleTarget& sample, const domain::MacroFieldView& view)
{
    return sample.nodes.empty() ? static_cast<std::size_t>(view.num_nodes())
                                : sample.nodes.size();
}

void ConvergenceMonitor::process(core::Index step, int /*parity*/) const {
    // Only check at the configured interval; the driver may call every step.
    if (interval_ == 0 || step % interval_ != 0)
        return;

    const auto views = sample_views();
    if (!views)
        return;

    std::size_t count = 0;
    for (std::size_t b = 0; b < views->size(); ++b)
        count += sampled_count(samples_[b], (*views)[b]);
    if (count == 0)
        return;

    // 块数或节点表变了，参考场里的下标就对不上，只能重建参考。
    const bool have_reference = prev_u_.size() == 3 * count;
    if (!have_reference)
        prev_u_.assign(3 * count, core::real_t{0});

    core::real_t diff_sq = 0;
    core::real_t vel_sq = 0;
    core::real_t max_diff = 0;
    core::real_t max_vel = 0;
    bool nan_detected = false;

    std::size_t slot = 0;
    for (std::size_t b = 0; b < views->size(); ++b) {
        const auto& view = (*views)[b];
        const auto& nodes = samples_[b].nodes;
        const std::size_t n = sampled_count(samples_[b], view);
        for (std::size_t i = 0; i < n; ++i, ++slot) {
            const core::Index idx =
                nodes.empty() ? static_cast<core::Index>(i) : nodes[i];
            const core::real_t ux = view.ux(idx);
            const core::real_t uy = view.uy(idx);
            const core::real_t uz = view.uz(idx);

            if (!have_reference) {
                prev_u_[3 * slot + 0] = ux;
                prev_u_[3 * slot + 1] = uy;
                prev_u_[3 * slot + 2] = uz;
                continue;
            }

            if (std::isnan(ux) || std::isnan(uy) || std::isnan(uz))
                nan_detected = true;

            const core::real_t dux = ux - prev_u_[3 * slot + 0];
            const core::real_t duy = uy - prev_u_[3 * slot + 1];
            const core::real_t duz = uz - prev_u_[3 * slot + 2];

            const core::real_t d2 = dux * dux + duy * duy + duz * duz;
            const core::real_t v2 = ux * ux + uy * uy + uz * uz;
            diff_sq += d2;
            vel_sq += v2;
            max_diff = std::max(max_diff, std::sqrt(d2));
            max_vel = std::max(max_vel, std::sqrt(v2));

            prev_u_[3 * slot + 0] = ux;
            prev_u_[3 * slot + 1] = uy;
            prev_u_[3 * slot + 2] = uz;
        }
    }

    // First sample (or a shape change) only establishes the reference.
    if (!have_reference)
        return;

    // Warmup only suppresses the verdict below; residual sampling, logging and
    // CSV output keep running from the first comparable sample.
    //
    // 同一算子的量打包归约：求和量（含 NaN 标志）一次、最大量一次，把每样本
    // 的集合通信从五次降到两次。
    std::array<core::real_t, 3> sums{
        diff_sq, vel_sq, nan_detected ? core::real_t{1} : core::real_t{0}};
    std::array<core::real_t, 2> maxes{max_diff, max_vel};
    communication::global_sum_array(
        core::span<core::real_t>(sums.data(), sums.size()));
    communication::global_max_array(
        core::span<core::real_t>(maxes.data(), maxes.size()));

    const core::real_t g_diff_sq = sums[kSumDiffSq];
    const core::real_t g_vel_sq = sums[kSumVelSq];
    const core::real_t g_max_diff = maxes[kMaxDiff];
    const core::real_t g_max_vel = maxes[kMaxVel];
    const bool g_nan = sums[kSumNan] != core::real_t{0};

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
