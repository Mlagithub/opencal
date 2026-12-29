#include <OpenCAL/observers/convergence_monitor.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/block_sampling.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace opencal::observers
{

    ConvergenceMonitor::ConvergenceMonitor(std::vector<SampleTarget> samples, core::Index interval,
                                           core::real_t tolerance)
        : ObserverBase(interval), samples_(std::move(samples)), tolerance_(tolerance)
    {
    }

    ConvergenceMonitor::~ConvergenceMonitor() = default;

    namespace
    {
        constexpr core::real_t kVelocityDivergenceLimit = 100.0;
        constexpr core::real_t kNormFloor = 1e-30;
        constexpr core::real_t kScaleFloor = 1e-12;

        // 打包数组里的槽位：同一算子的量在一次 Allreduce 里一起归约。
        constexpr std::size_t kSumDiffSq = 0;
        constexpr std::size_t kSumVelSq = 1;
        constexpr std::size_t kSumNan = 2;
        constexpr std::size_t kSumMissing = 3;
        constexpr std::size_t kSumNoReference = 4;
        constexpr std::size_t kMaxDiff = 0;
        constexpr std::size_t kMaxVel = 1;
    } // namespace

    void ConvergenceMonitor::set_csv_output(const std::string &path)
    {
        // 残差是全局归约后的单份结果，只让 rank 0 打开并追加同一路径；多 rank
        // 同时打开会互相截断或交错写出，破坏多次运行的逐字节稳定性。
        const auto &mpi = communication::MpiGuard::instance();
        if (mpi.enabled() && mpi.rank() != 0)
            return;
        csv_file_.open(path);
        // Opening is part of the run's I/O contract: a residual series that
        // silently never existed would make a convergence verdict unauditable.
        ASSERT_ENSURE(csv_file_.is_open(), FileWriteError, "ConvergenceMonitor",
                      "cannot open CSV output file '" + path + "'");
        csv_file_ << "Step,ResidualL2,ResidualLinf,MaxVelocity\n";
        ASSERT_ENSURE(csv_file_.good(), FileWriteError, "ConvergenceMonitor",
                      "failed to write CSV header to '" + path + "'");
    }

    std::optional<std::vector<domain::MacroFieldView>> ConvergenceMonitor::sample_views() const
    {
        std::vector<domain::MacroFieldView> views;
        views.reserve(samples_.size());
        const SamplingView sampling;
        for (const auto &sample : samples_)
        {
            const auto view = sampling.live_macro(sample);
            if (!view)
                return std::nullopt;
            views.push_back(*view);
        }
        return views;
    }

    std::size_t ConvergenceMonitor::sampled_count(const SampleTarget &sample,
                                                  const domain::MacroFieldView &view)
    {
        return sample.nodes.empty() ? static_cast<std::size_t>(view.num_nodes())
                                    : sample.nodes.size();
    }

    void ConvergenceMonitor::process(core::Index step, int /*parity*/) const
    {
        // Only check at the configured interval; the driver may call every step.
        if (interval_ == 0 || step % interval_ != 0)
            return;

        const auto views = sample_views();
        std::size_t count = 0;
        if (views)
        {
            for (std::size_t b = 0; b < views->size(); ++b)
                count += sampled_count(samples_[b], (*views)[b]);
        }

        // 缺视图时本 rank 无法参与统计；标志随求和量一起归约，让所有 rank 对
        // 「整次采样作废」得出同一结论，而不是在集合通信前各自返回。没有可采样
        // 节点（count == 0）不算缺视图：它贡献 0 并照常参与两次归约。
        const bool local_missing = !views;
        // 块数或节点表变了，参考场里的下标就对不上，只能重建参考。
        const bool have_reference = !local_missing && prev_u_.size() == 3 * count;

        core::real_t diff_sq = 0;
        core::real_t vel_sq = 0;
        core::real_t max_diff = 0;
        core::real_t max_vel = 0;
        bool nan_detected = false;

        // 只读参考场：等归约确认所有 rank 都可用后才写回，缺视图作废时
        // prev_u_ 必须保持原样。
        if (have_reference)
        {
            std::size_t slot = 0;
            for (std::size_t b = 0; b < views->size(); ++b)
            {
                const auto &view = (*views)[b];
                const auto &nodes = samples_[b].nodes;
                const core::real_t weight = samples_[b].volume_weight;
                const std::size_t n = sampled_count(samples_[b], view);
                for (std::size_t i = 0; i < n; ++i, ++slot)
                {
                    const core::Index idx = nodes.empty() ? static_cast<core::Index>(i) : nodes[i];
                    const core::real_t ux = view.ux(idx);
                    const core::real_t uy = view.uy(idx);
                    const core::real_t uz = view.uz(idx);

                    if (std::isnan(ux) || std::isnan(uy) || std::isnan(uz))
                        nan_detected = true;

                    const core::real_t dux = ux - prev_u_[3 * slot + 0];
                    const core::real_t duy = uy - prev_u_[3 * slot + 1];
                    const core::real_t duz = uz - prev_u_[3 * slot + 2];

                    const core::real_t d2 = dux * dux + duy * duy + duz * duz;
                    const core::real_t v2 = ux * ux + uy * uy + uz * uz;
                    // Volume-weighted sums: a fine cell carries 1/2^dim of a
                    // base cell, so the L2 norm is grid-independent.
                    diff_sq += d2 * weight;
                    vel_sq += v2 * weight;
                    max_diff = std::max(max_diff, std::sqrt(d2));
                    max_vel = std::max(max_vel, std::sqrt(v2));
                }
            }
        }

        // 同一算子的量打包归约：求和量（含 NaN、缺视图、参考场缺失标志）一次、
        // 最大量一次，把每样本的集合通信次数固定为两次。
        std::array<core::real_t, 5> sums{diff_sq, vel_sq,
                                         nan_detected ? core::real_t{1} : core::real_t{0},
                                         local_missing ? core::real_t{1} : core::real_t{0},
                                         have_reference ? core::real_t{0} : core::real_t{1}};
        std::array<core::real_t, 2> maxes{max_diff, max_vel};
        communication::global_sum_array(core::span<core::real_t>(sums.data(), sums.size()));
        communication::global_max_array(core::span<core::real_t>(maxes.data(), maxes.size()));

        if (sums[kSumMissing] != core::real_t{0})
        {
            // 同一步内只提示一次，否则每步刷屏。
            if (warned_step_ != step)
            {
                warned_step_ = step;
                OPENCAL_WARN("ConvergenceMonitor: macro views unavailable at step ", step,
                             "; the whole sample is skipped");
            }
            return;
        }

        // 任一 rank 缺少参考场（首次采样、尺寸变化或刚从缺视图恢复）时所有 rank
        // 一起重建参考，避免部分 rank 带着旧参考进入下一次残差比较。
        if (sums[kSumNoReference] != core::real_t{0})
        {
            prev_u_.assign(3 * count, core::real_t{0});
            std::size_t slot = 0;
            for (std::size_t b = 0; b < views->size(); ++b)
            {
                const auto &view = (*views)[b];
                const auto &nodes = samples_[b].nodes;
                const std::size_t n = sampled_count(samples_[b], view);
                for (std::size_t i = 0; i < n; ++i, ++slot)
                {
                    const core::Index idx = nodes.empty() ? static_cast<core::Index>(i) : nodes[i];
                    prev_u_[3 * slot + 0] = view.ux(idx);
                    prev_u_[3 * slot + 1] = view.uy(idx);
                    prev_u_[3 * slot + 2] = view.uz(idx);
                }
            }
            return;
        }

        // 全局可用且参考场一致：把参考场推进到当前值，后续分支只做判定。
        {
            std::size_t slot = 0;
            for (std::size_t b = 0; b < views->size(); ++b)
            {
                const auto &view = (*views)[b];
                const auto &nodes = samples_[b].nodes;
                const std::size_t n = sampled_count(samples_[b], view);
                for (std::size_t i = 0; i < n; ++i, ++slot)
                {
                    const core::Index idx = nodes.empty() ? static_cast<core::Index>(i) : nodes[i];
                    prev_u_[3 * slot + 0] = view.ux(idx);
                    prev_u_[3 * slot + 1] = view.uy(idx);
                    prev_u_[3 * slot + 2] = view.uz(idx);
                }
            }
        }

        const core::real_t g_diff_sq = sums[kSumDiffSq];
        const core::real_t g_vel_sq = sums[kSumVelSq];
        const core::real_t g_max_diff = maxes[kMaxDiff];
        const core::real_t g_max_vel = maxes[kMaxVel];
        const bool g_nan = sums[kSumNan] != core::real_t{0};

        residual_ = std::sqrt(g_diff_sq / std::max(g_vel_sq, kNormFloor));
        residual_linf_ = g_max_diff / std::max(g_max_vel, kScaleFloor);
        last_raw_diff_ = g_max_diff;

        if (g_nan || !std::isfinite(residual_) || !std::isfinite(residual_linf_) ||
            g_max_vel > kVelocityDivergenceLimit)
        {
            diverged_ = true;
            OPENCAL_WARN("ConvergenceMonitor: divergence detected at step ", step,
                         "  residual=", residual_, "  max_vel=", g_max_vel);
            return;
        }

        const core::real_t res = residual_;

        if (step > warmup_steps_)
        {
            switch (mode_)
            {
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
                if (below_streak_ >= consecutive_checks_ && res < factor_ * peak_residual_)
                    converged_ = true;
                break;
            }
        }
        else
        {
            converged_ = false;
        }

        OPENCAL_INFO("Step ", step, "  residual=", res, " (L2)  linf=", residual_linf_);

        if (csv_file_.is_open())
        {
            csv_file_ << step << ',' << res << ',' << residual_linf_ << ',' << g_max_vel << '\n';
            ASSERT_ENSURE(csv_file_.good(), FileWriteError, "ConvergenceMonitor",
                          "failed to write CSV row at step " + std::to_string(step));
        }
    }

} // namespace opencal::observers
