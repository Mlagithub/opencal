#pragma once

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/csv_format.hpp>
#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/observers/output_naming.hpp>

#include <fstream>
#include <string>
#include <vector>

namespace opencal::observers
{

    /**
     * @brief Common base class for CSV time-series observers.
     *
     * Eliminates ~70% of the boilerplate shared by PointProbe, DragForce,
     * and future observers: file open/close, interval gating, CSV header
     * writing, and row formatting.
     *
     * Subclasses only need to implement:
     *   std::vector<core::real_t> compute(Index step, int parity) const;
     *
     * The base class automatically prepends the step number as the first column.
     *
     * ## Two-phase initialization
     *
     * The default constructor defers file setup.  Subclasses call
     * configure_csv() from their configure() override to complete
     * initialisation.
     */
    class CsvTimeSeriesObserver : public ObserverBase
    {
      public:
        /// Default constructor — defers file initialisation to configure_csv().
        CsvTimeSeriesObserver() : ObserverBase(100)
        {
        }

        /// Legacy constructor — opens the file immediately.
        CsvTimeSeriesObserver(const std::string &filepath, core::Index interval,
                              const std::vector<std::string> &columns,
                              bool is_global_reduced = true)
            : ObserverBase(interval), is_global_reduced_(is_global_reduced)
        {
            init_file(filepath, columns);
        }

        ~CsvTimeSeriesObserver() override
        {
            if (out_.is_open())
            {
                // 收尾 flush：逐采样 flush 会把每个采样点变成一次系统调用。
                out_.flush();
                out_.close();
            }
        }

        void process(core::Index step, int parity) const final
        {
            if (step % interval_ != 0)
                return;
            // 归约型观测的 compute() 内部就是一次 Allreduce：每个 rank 都必须进去，
            // 否则根 rank 会永久等在归约上。非根 rank 只是不写文件。
            if (!out_.is_open() && !is_global_reduced_)
                return;
            write_rows(step, parity);
        }

        /// 计算某一步的采样值，不触碰输出文件；供程序化取数与单元测试使用。
        std::vector<core::real_t> sample_values(core::Index step, int parity) const
        {
            return compute(step, parity);
        }

        /// 收尾把攒在缓冲里的行刷出去。
        ///
        /// 正常的关闭靠 ofstream 的析构，但长跑算例被强杀时最后不到一批的行会
        /// 丢掉；收尾入口是统一且幂等的，放在这里成本为零。
        void finalize() override
        {
            if (!out_.is_open())
                return;
            flush_rows();
            out_.flush();
            ASSERT_ENSURE(out_.good(), FileWriteError, "CsvTimeSeriesObserver",
                          "failed to flush CSV output during finalize");
        }

      protected:
        /// Emits the sample(s) of one step.  Observers whose sample spans several
        /// rows (a line or a plane) override this; the default writes one row built
        /// from compute().
        virtual void write_rows(core::Index step, int parity) const
        {
            auto values = compute(step, parity);
            // 空值表示本次采样作废（例如某块拿不到宏观场）：写一行只有步号的
            // 记录会破坏下游对时间序列的假设。
            if (values.empty())
                return;
            if (!out_.is_open())
                return;
            row_.clear();
            csv::append_int(row_, step);
            for (auto v : values)
            {
                csv::append_separator(row_);
                csv::append_value(row_, v);
            }
            row_ += '\n';
            flush_rows();
        }

        /// 把 `row_` 里攒好的一批行一次写出。逐值流插入会让每个值都走一遍
        /// 格式化状态机，且多行样本会被拆成多次写。
        void flush_rows() const
        {
            if (!out_.is_open() || row_.empty())
                return;
            out_.write(row_.data(), static_cast<std::streamsize>(row_.size()));
            row_.clear();
            ASSERT_ENSURE(out_.good(), FileWriteError, "CsvTimeSeriesObserver",
                          "failed to write CSV output");
            if (++rows_since_flush_ >= csv::kFlushEveryRows)
            {
                OPENCAL_TRACE("CsvObserver: flush after ", csv::kFlushEveryRows, " row(s)");
                out_.flush();
                ASSERT_ENSURE(out_.good(), FileWriteError, "CsvTimeSeriesObserver",
                              "failed to flush CSV output");
                rows_since_flush_ = 0;
            }
        }

        /// Deferred initialisation — opens the CSV file and writes the header.
        /// Called from subclass configure() implementations.
        void configure_csv(const std::string &filepath, core::Index interval,
                           const std::vector<std::string> &columns, bool is_global_reduced = true)
        {
            interval_ = interval;
            is_global_reduced_ = is_global_reduced;
            init_file(filepath, columns);
        }

        /// Write the CSV header line.
        void write_header(const std::vector<std::string> &columns)
        {
            if (out_.is_open())
            {
                out_ << "Step";
                for (const auto &col : columns)
                {
                    out_ << "," << col;
                }
                out_ << "\n";
                ASSERT_ENSURE(out_.good(), FileWriteError, "CsvTimeSeriesObserver",
                              "failed to write CSV header");
            }
        }

        /// Subclass hook: compute one row of values (step auto-prepended).
        virtual std::vector<core::real_t> compute(core::Index step, int parity) const = 0;

        /// Append MPI rank suffix to prevent write conflicts across ranks.
        static std::string mpi_safe_path(const std::string &path)
        {
            return naming::tagged_path(path, naming::local_key(0, false));
        }

        bool is_global_reduced_ = true;
        mutable std::ofstream out_;
        /// 行拼装用的复用缓冲区：子类的 write_rows 也往这里写。
        mutable std::string row_;
        /// 攒够 csv::kFlushEveryRows 行才 flush 一次；其余交给 ofstream 缓冲与析构。
        mutable core::Index rows_since_flush_ = 0;

      private:
        void init_file(const std::string &filepath, const std::vector<std::string> &columns)
        {
            std::string final_path = filepath;
            auto &mpi = communication::MpiGuard::instance();
            bool should_open = true;
            if (mpi.enabled())
            {
                if (is_global_reduced_)
                {
                    should_open = (mpi.rank() == 0);
                }
                else
                {
                    final_path = mpi_safe_path(filepath);
                }
            }
            if (should_open)
            {
                out_.open(final_path);
                // A probe that cannot open its file used to leave the run
                // "successful" with no time series; opening is part of the
                // run's I/O contract and must fail the run instead.
                ASSERT_ENSURE(out_.is_open(), FileWriteError, "CsvTimeSeriesObserver",
                              "cannot open CSV output file '" + final_path + "'");
                write_header(columns);
            }
        }
    };

} // namespace opencal::observers
