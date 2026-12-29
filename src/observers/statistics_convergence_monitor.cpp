#include <OpenCAL/observers/statistics_convergence_monitor.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_format.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>

namespace opencal::observers
{

    StatisticsConvergenceMonitor::StatisticsConvergenceMonitor(std::vector<SampleTarget> samples,
                                                               core::Index check_interval,
                                                               core::Index window_size,
                                                               core::real_t tolerance,
                                                               core::Index warmup_steps)
        : ObserverBase(check_interval), samples_(std::move(samples)), window_size_(window_size),
          tolerance_(tolerance), warmup_steps_(warmup_steps)
    {
    }

    StatisticsConvergenceMonitor::~StatisticsConvergenceMonitor() = default;

    void StatisticsConvergenceMonitor::process(core::Index step, int /*parity*/) const
    {
        // Mirrors should_execute: interval samples, plus early samples until the
        // sliding window is full.
        const bool window_full = window_.size() >= static_cast<std::size_t>(window_size_);
        if ((interval_ == 0 || step % interval_ != 0) && window_full)
            return;

        // 1. Local kinetic-energy sum and node count.  Each rank contributes its
        //    own blocks; every block has to answer, otherwise the average would
        //    cover only part of the subdomain.  A missing view is folded into the
        //    same reduction instead of returning early, so no rank can enter the
        //    next collective while another already skipped it.
        core::real_t local_sum = core::real_t(0);
        core::real_t local_count = core::real_t(0);
        bool local_missing = false;
        const SamplingView sampling;
        for (const auto &sample : samples_)
        {
            const auto view = sampling.live_macro(sample);
            if (!view)
            {
                local_missing = true;
                continue;
            }
            // 空节点表表示整个视图；非空时只统计列出的本块节点。
            const core::Index n = sample.nodes.empty()
                                      ? static_cast<core::Index>(view->num_nodes())
                                      : static_cast<core::Index>(sample.nodes.size());
            for (core::Index i = 0; i < n; ++i)
            {
                const core::Index idx = sample.nodes.empty() ? i : sample.nodes[i];
                const core::real_t ux = view->ux(idx);
                const core::real_t uy = view->uy(idx);
                const core::real_t uz = view->uz(idx);
                local_sum += 0.5 * (ux * ux + uy * uy + uz * uz) * sample.volume_weight;
            }
            local_count += static_cast<core::real_t>(n) * sample.volume_weight;
        }

        // 2. Global reduction: energy sum, fluid count and the missing-view flag
        //    in one packed collective.
        std::array<core::real_t, 3> sums{local_sum, local_count,
                                         local_missing ? core::real_t(1) : core::real_t(0)};
        communication::global_sum_array(core::span<core::real_t>(sums.data(), sums.size()));
        if (sums[2] != core::real_t(0))
        {
            if (warned_step_ != step)
            {
                warned_step_ = step;
                OPENCAL_WARN("StatisticsConvergenceMonitor: macro views unavailable "
                             "at step ",
                             step, "; the whole sample is skipped");
            }
            return;
        }
        const core::real_t g_sum = sums[0];
        const core::real_t g_count = sums[1];
        const core::real_t E = g_sum / std::max(g_count, core::real_t{1});

        // 3. Sliding window
        window_.push_back(E);
        if (window_.size() > static_cast<std::size_t>(window_size_))
            window_.pop_front();

        if (window_.size() < 2)
        {
            OPENCAL_INFO("StatsConverge step=", static_cast<long long>(step),
                         "  E=", static_cast<double>(E), "  (collecting samples ", window_.size(),
                         "/", window_size_, ")");
            return;
        }

        // 4. Mean and relative standard deviation
        core::real_t sum = 0.0;
        for (core::real_t v : window_)
            sum += v;
        const core::real_t mean =
            sum / static_cast<core::real_t>(static_cast<core::Index>(window_.size()));

        core::real_t var_sum = 0.0;
        for (core::real_t v : window_)
        {
            const core::real_t d = v - mean;
            var_sum += d * d;
        }
        const core::real_t stddev = std::sqrt(
            var_sum / static_cast<core::real_t>(static_cast<core::Index>(window_.size())));
        const core::real_t rel_std = (mean > 1e-30) ? (stddev / mean) : 1.0;

        mean_energy_ = mean;
        rel_std_ = rel_std;

        OPENCAL_INFO("StatsConverge step=", static_cast<long long>(step),
                     "  E=", static_cast<double>(E), "  mean=", static_cast<double>(mean),
                     "  σ/E=", static_cast<double>(rel_std),
                     "  threshold=", static_cast<double>(tolerance_));

        if (csv_file_.is_open())
        {
            // 行拼装进复用缓冲再一次写出：逐值流插入既慢，又在每个样本后 flush，
            // 把统计监控变成了系统调用热点。
            csv_row_.clear();
            csv::append_int(csv_row_, step);
            csv::append_separator(csv_row_);
            csv::append_value(csv_row_, static_cast<double>(E));
            csv::append_separator(csv_row_);
            csv::append_value(csv_row_, static_cast<double>(mean));
            csv::append_separator(csv_row_);
            csv::append_value(csv_row_, static_cast<double>(rel_std));
            csv_row_ += '\n';
            csv_file_.write(csv_row_.data(), static_cast<std::streamsize>(csv_row_.size()));
            ASSERT_ENSURE(csv_file_.good(), FileWriteError, "StatisticsConvergenceMonitor",
                          "failed to write CSV row at step " + std::to_string(step));
            if (++csv_rows_since_flush_ >= csv::kFlushEveryRows)
            {
                OPENCAL_TRACE("StatisticsConvergenceMonitor: flush after ", csv::kFlushEveryRows,
                              " row(s)");
                csv_file_.flush();
                ASSERT_ENSURE(csv_file_.good(), FileWriteError, "StatisticsConvergenceMonitor",
                              "failed to flush CSV output");
                csv_rows_since_flush_ = 0;
            }
        }

        // No verdict during the initial transient: samples collected there only
        // fill the window, they cannot declare stationarity.
        if (step > warmup_steps_)
            converged_ = (rel_std < tolerance_);
        else
            converged_ = false;
    }

} // namespace opencal::observers
