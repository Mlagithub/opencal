#pragma once

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/performance_timer.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_format.hpp>
#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/observers/output_naming.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

namespace opencal::observers
{

    /**
     * @brief Periodic performance reporter.
     *
     * Reads accumulated timing stats from the Scheduler's PerformanceRegistry
     * every N steps.  Computes MLUPS and phase/Sweep breakdown, prints a
     * summary to the log, and appends a row to a CSV file.
     *
     * The registry is reset after each sample so the next interval starts fresh.
     */
    class PerformanceObserver : public ObserverBase
    {
      public:
        PerformanceObserver() = default;

        /// Legacy constructor — kept for backward compatibility.
        /// Note: scheduler_ is empty; use configure() for proper initialization.
        PerformanceObserver(pipeline::PerformanceRegistry & /*reg*/, const std::string &csv_path,
                            core::Index num_nodes, core::Index /*interval*/)
            : csv_path_(csv_path), num_nodes_(num_nodes)
        {
            session_start_ = std::chrono::steady_clock::now();
        }

        void configure_impl(const pipeline::ObserverFactoryArgs &args) override
        {
            // 每 rank 一份文件：计时是本 rank 的数据，只让 rank 0 写会让其余 rank
            // 的负载不均衡在输出里消失；带上 rank 后缀后每个文件仍只有一个写者，
            // 不会被多个 rank 的行交错写入。
            csv_path_ = naming::tagged_path(args.output_path, naming::local_key(0, false));
            // 吞吐的分母是本 rank 推进的格子数：墙钟只覆盖本进程，用全局格点数
            // 会把 MLUPS 放大到接近 rank 数倍。
            num_nodes_ = SamplingView().owning_node_count(args.sim);
            if (num_nodes_ == 0)
                // 没有装配块（库调用与单测）：退回配置里的全局格点数。
                num_nodes_ = args.run_config.grid.num_nodes();
            // Access the driver's registry via direct reference (avoiding the
            // assembly member keeps observer construction independent of layout).
            reg_ = &args.driver.perf_registry();
            session_start_ = std::chrono::steady_clock::now();
        }

        /// PerformanceObserver reads ONLY the GPU performance counters;
        /// it never touches host-side macro or PDF fields — no D2H needed.
        bool needs_host_macro() const override
        {
            return false;
        }

        /// 实际写入的 CSV 路径（已带 rank 后缀）。观察器自己开文件，
        /// 因此路径只能从它这里读到。
        const std::string &output_path() const
        {
            return csv_path_;
        }

        /// 吞吐统计使用的格点数：本 rank 自有区的节点总数。
        core::Index counted_nodes() const
        {
            return num_nodes_;
        }

        /// 收尾把最后不到一批的计时行刷出去：本观察器就是给长跑监控用的，被强杀
        /// 时丢掉尾部样本会让监控数据在时间轴上缺一截。
        void finalize() override
        {
            if (csv_file_.is_open())
                csv_file_.flush();
        }

        /// It depends on no representation capability at all: the timings live on
        /// the driver's PerformanceRegistry, so the common macro requirement of
        /// the default check does not apply.
        bool supports(const IObservationServices & /*services*/) const override
        {
            return true;
        }

        void process(core::Index step, int /*parity*/) const override
        {
            if (!reg_)
            {
                OPENCAL_WARN("PerformanceObserver: Registry not set — skipping.");
                return;
            }
            const auto elapsed = reg_->elapsed_steps();
            if (elapsed == 0)
                return;

            // ---- Compute metrics ----
            const double wall_s = static_cast<double>(reg_->step_wall_ns()) * 1e-9;
            const double mlups =
                (wall_s > 0.0)
                    ? (static_cast<double>(num_nodes_) * static_cast<double>(elapsed) * 1e-6) /
                          wall_s
                    : 0.0;

            const double total_us = wall_s * 1e6;

            auto phase_us = [&](SweepPhase id) -> double
            { return static_cast<double>(reg_->phase(id).total_ns) * 1e-3; };

            auto pct = [&](double us) -> double
            { return (total_us > 0.0) ? (us / total_us * 100.0) : 0.0; };

            std::array<double, pipeline::kNumPhases> phase_values{};
            for (std::size_t i = 0; i < phase_values.size(); ++i)
                phase_values[i] = phase_us(static_cast<SweepPhase>(i));

            // ---- Session elapsed ----
            const auto now = std::chrono::steady_clock::now();
            const double session_s =
                static_cast<double>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(now - session_start_)
                        .count()) *
                1e-9;

            // ---- Log output ----
            std::ostringstream oss;
            oss << "MLUPS: " << std::fixed << std::setprecision(1) << mlups
                << " | Wall: " << std::setprecision(2) << wall_s << "s"
                << " | Session: " << std::setprecision(1) << session_s << "s"
                << " | Steps: " << elapsed;
            OPENCAL_INFO("[Perf] Step ", step, " | ", oss.str());

            // Phase breakdown — one row per sweep phase bucket.
            for (std::size_t i = 0; i < phase_values.size(); ++i)
            {
                std::ostringstream ps;
                ps << "  Phase " << std::left << std::setw(15)
                   << to_string(static_cast<SweepPhase>(i)) << std::right << std::fixed
                   << std::setprecision(2) << phase_values[i] << " us (" << std::setprecision(1)
                   << pct(phase_values[i]) << "%)";
                OPENCAL_INFO(ps.str());
            }

            // Per-sweep breakdown
            const auto &sweeps = reg_->sweeps();
            if (!sweeps.empty())
            {
                OPENCAL_INFO("  Sweeps:");
                for (const auto &s : sweeps)
                {
                    double us = static_cast<double>(s.total_ns) * 1e-3;
                    std::ostringstream ss;
                    ss << "    " << s.label << ":  " << std::fixed << std::setprecision(2) << us
                       << " us (" << std::setprecision(1) << pct(us) << "%)  [" << s.call_count
                       << " calls]";
                    OPENCAL_INFO(ss.str());
                }
            }

            // ---- CSV output ----
            write_csv(step, wall_s, session_s, mlups, phase_values, sweeps);

            // ---- Reset for next interval ----
            reg_->reset();
        }

      private:
        void write_csv(core::Index step, double wall_s, double session_s, double mlups,
                       const std::array<double, pipeline::kNumPhases> &phase_values,
                       const std::vector<pipeline::SweepTiming> &sweeps) const
        {
            // 文件常开：每个采样点重开一次会把纯追加变成 open/close 加一遍路径
            // 解析；表头只在首次打开时写。
            if (!csv_file_.is_open())
            {
                csv_file_.open(csv_path_, std::ios::trunc);
                ASSERT_ENSURE(csv_file_.is_open(), FileWriteError, "PerformanceObserver",
                              "cannot open CSV output file '" + csv_path_ + "'");

                csv_file_ << "Step,Wall_s,Session_s,MLUPS";
                for (std::size_t i = 0; i < phase_values.size(); ++i)
                    csv_file_ << ",Phase" << to_string(static_cast<SweepPhase>(i)) << "_us";
                for (const auto &s : sweeps)
                {
                    csv_file_ << "," << s.label << "_us";
                }
                csv_file_ << "\n";
                ASSERT_ENSURE(csv_file_.good(), FileWriteError, "PerformanceObserver",
                              "failed to write CSV header to '" + csv_path_ + "'");
            }

            csv_row_.clear();
            csv::append_int(csv_row_, step);
            csv::append_separator(csv_row_);
            csv::append_fixed(csv_row_, wall_s);
            csv::append_separator(csv_row_);
            csv::append_fixed(csv_row_, session_s);
            csv::append_separator(csv_row_);
            csv::append_fixed(csv_row_, mlups);
            for (double us : phase_values)
            {
                csv::append_separator(csv_row_);
                csv::append_fixed(csv_row_, us);
            }
            for (const auto &s : sweeps)
            {
                csv::append_separator(csv_row_);
                csv::append_fixed(csv_row_, static_cast<double>(s.total_ns) * 1e-3);
            }
            csv_row_ += '\n';
            csv_file_.write(csv_row_.data(), static_cast<std::streamsize>(csv_row_.size()));
            ASSERT_ENSURE(csv_file_.good(), FileWriteError, "PerformanceObserver",
                          "failed to write CSV row at step " + std::to_string(step));

            if (++rows_since_flush_ >= csv::kFlushEveryRows)
            {
                OPENCAL_TRACE("PerformanceObserver: flush after ", csv::kFlushEveryRows, " row(s)");
                csv_file_.flush();
                ASSERT_ENSURE(csv_file_.good(), FileWriteError, "PerformanceObserver",
                              "failed to flush CSV output '" + csv_path_ + "'");
                rows_since_flush_ = 0;
            }
        }

        pipeline::PerformanceRegistry *reg_ = nullptr;
        std::string csv_path_;
        core::Index num_nodes_ = 0;

        mutable std::ofstream csv_file_;
        mutable std::string csv_row_;
        /// 攒够 csv::kFlushEveryRows 行才 flush 一次；析构时 ofstream 兜底。
        mutable core::Index rows_since_flush_ = 0;
        mutable std::chrono::steady_clock::time_point session_start_;
    };

} // namespace opencal::observers

// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::PerformanceObserver,
                          "PerformanceObserver", performance_observer);
