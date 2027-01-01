#pragma once

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/interfaces/IConvergenceMonitor.hpp>
#include <OpenCAL/observers/convergence_monitor.hpp>

#include <deque>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace opencal::observers
{

    /// 一块在本步的宏观采样输入，定义在 block_sampling.hpp。
    struct SampleTarget;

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
     * The macro state is pulled per block, so the same monitor serves the PDF and
     * moment schemes: only the fluid nodes of every block this rank owns enter the
     * energy sum, and one reduction combines all blocks and ranks.
     */
    class StatisticsConvergenceMonitor : public ObserverBase, public core::IConvergenceMonitor
    {
      public:
        /// @param samples   每块的宏观场入口与本块采样节点
        /// @param check_interval  Steps between energy evaluations
        /// @param window_size     Number of recent samples in the sliding window
        /// @param tolerance       σ/Ē threshold for convergence
        StatisticsConvergenceMonitor(std::vector<SampleTarget> samples,
                                     core::Index check_interval = 100, core::Index window_size = 10,
                                     core::real_t tolerance = 1e-5, core::Index warmup_steps = 150);

        ~StatisticsConvergenceMonitor() override;

        /// Sample on the interval; before the window is full, sample every step so
        /// the statistic becomes available early instead of after
        /// interval × window_size steps.
        bool should_execute(core::Index step) const override
        {
            if (interval_ > 0 && step % interval_ == 0)
                return true;
            return window_.size() < static_cast<std::size_t>(window_size_);
        }

        void process(core::Index step, int /*parity*/) const override;

        // ── Queries ──────────────────────────────────────────────────────

        bool has_converged() const override
        {
            return converged_;
        }
        core::real_t relative_std() const
        {
            return rel_std_;
        }
        core::real_t mean_energy() const
        {
            return mean_energy_;
        }

        /// Samples are still collected during warmup, but no verdict is published
        /// before it: the initial transient must not be mistaken for stationarity.
        void set_warmup_steps(core::Index steps)
        {
            warmup_steps_ = steps;
        }

        void enable_csv_output(const std::string &path)
        {
            // 能量均值与 σ/E 已是全局归约结果，单份 CSV 只由 rank 0 打开与
            // 追加，其余 rank 不碰文件，避免截断与交错写入。
            const auto &mpi = communication::MpiGuard::instance();
            if (mpi.enabled() && mpi.rank() != 0)
                return;
            csv_file_.open(path);
            ASSERT_ENSURE(csv_file_.is_open(), FileWriteError, "StatisticsConvergenceMonitor",
                          "cannot open CSV output file '" + path + "'");
        }

        /// 收尾把最后不到一批的样本行刷出去：CSV 走批量缓冲后，正常退出靠析构
        /// 兜底，被强杀时会丢掉尾部不足一批的行。
        void finalize() override
        {
            if (!csv_file_.is_open())
                return;
            csv_file_.flush();
            ASSERT_ENSURE(csv_file_.good(), FileWriteError, "StatisticsConvergenceMonitor",
                          "failed to flush CSV output during finalize");
        }

      private:
        std::vector<SampleTarget> samples_;
        core::Index window_size_;
        core::real_t tolerance_;
        core::Index warmup_steps_;

        mutable std::deque<core::real_t> window_;
        mutable core::real_t rel_std_ = 1.0;
        mutable core::real_t mean_energy_ = 0.0;
        mutable bool converged_ = false;

        mutable std::ofstream csv_file_;
        /// 行拼装缓冲与 flush 计数：CSV 不再每样本 flush 一次。
        mutable std::string csv_row_;
        mutable core::Index csv_rows_since_flush_ = 0;
        /// 上一次「缺宏观视图」告警的步号：同一步内只提示一次。
        mutable std::optional<core::Index> warned_step_;
    };

} // namespace opencal::observers
