// ============================================================================
//  test_csv_format.cpp — CSV 数值格式与 std::ostream 的逐字节等价性
// ============================================================================
//
//  P2-1 把逐值流插入换成复用的字符串缓冲 + to_chars。格式一旦漂移，历史基线
//  文件全部失效，所以这里直接和 ostream 的输出逐字节比对，而不是信任“看起来
//  一样”。

#include <OpenCAL/observers/csv_format.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/pipeline/observation.hpp>

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace
{

    using opencal::core::Index;
    using opencal::core::real_t;

    std::string read_text(const std::string &path)
    {
        // 文本模式读：生产端是文本 ofstream，Windows 下换行是 CRLF；这里要和
        // ostream 的内存字节（LF）比较的是文本内容，而不是磁盘编码。
        std::ifstream in(path);
        std::ostringstream buffer;
        buffer << in.rdbuf();
        return buffer.str();
    }

    std::string make_temp_dir(const std::string &name)
    {
        auto dir = std::filesystem::temp_directory_path() / ("opencal_csv_" + name);
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        return dir.string();
    }

    TEST(CsvFormat, GeneralMatchesOstreamDefault)
    {
        const real_t values[] = {
            static_cast<real_t>(1.0 / 3.0),   static_cast<real_t>(1e-7), static_cast<real_t>(-0.0),
            static_cast<real_t>(123456789.0), static_cast<real_t>(0.1),
        };

        for (real_t value : values)
        {
            std::ostringstream reference;
            reference << value;

            std::string formatted;
            opencal::observers::csv::append_value(formatted, value);
            EXPECT_EQ(formatted, reference.str());
        }
    }

    TEST(CsvFormat, FixedMatchesOstreamFixed)
    {
        const double values[] = {1.0 / 3.0, 1e20, -0.0, 1234.5678, 1e-9};

        for (double value : values)
        {
            std::ostringstream reference;
            reference << std::fixed << std::setprecision(6) << value;

            std::string formatted;
            opencal::observers::csv::append_fixed(formatted, value);
            EXPECT_EQ(formatted, reference.str());
        }
    }

    /// 用固定样本驱动基类的行拼装，再与 ostream 拼出的整份文件比对。
    class FixedSampleObserver : public opencal::observers::CsvTimeSeriesObserver
    {
      public:
        void configure_for_test(const std::string &path)
        {
            configure_csv(path, /*interval=*/1, {"A", "B"},
                          /*is_global_reduced=*/false);
        }

        static std::vector<real_t> values()
        {
            return {static_cast<real_t>(1.0 / 3.0), static_cast<real_t>(-0.0)};
        }

      protected:
        std::vector<real_t> compute(Index /*step*/, int /*parity*/) const override
        {
            return values();
        }
    };

    /// 共享的 flush 批量只影响落盘时机，不影响内容：跨过多个批量后每一行都要在，
    /// 顺序与行号不变，尾部由析构刷出。
    TEST(CsvObserver, SharedFlushBatchKeepsEveryRow)
    {
        const std::string dir = make_temp_dir("batch");
        const std::string path = dir + "/probe.csv";
        const Index count = opencal::observers::csv::kFlushEveryRows * 2 + 3;

        {
            FixedSampleObserver observer;
            observer.configure_for_test(path);
            for (Index step = 0; step < count; ++step)
                observer.process(step, 0);
        }

        {
            std::ifstream in(path);
            ASSERT_TRUE(in.is_open());
            std::string line;
            ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
            EXPECT_EQ(line, "Step,A,B");

            Index rows = 0;
            while (std::getline(in, line))
            {
                std::ostringstream expected;
                expected << rows << ',' << FixedSampleObserver::values()[0] << ','
                         << FixedSampleObserver::values()[1];
                EXPECT_EQ(line, expected.str()) << "row " << rows;
                ++rows;
            }
            EXPECT_EQ(rows, count);
        }

        std::filesystem::remove_all(dir);
    }

    TEST(CsvObserver, RowBytesMatchOstream)
    {
        const std::string dir = make_temp_dir("row");
        const std::string path = dir + "/probe.csv";

        {
            FixedSampleObserver observer;
            observer.configure_for_test(path);
            observer.process(10, 0);
            observer.process(20, 0);
            // 行只在攒够一批或析构时才落盘，因此让观察器在这里结束生命周期，
            // 否则读到的是 ofstream 尚未 flush 的空文件。
        }

        std::ostringstream reference;
        reference << "Step,A,B\n";
        for (Index step : {Index(10), Index(20)})
        {
            const auto values = FixedSampleObserver::values();
            reference << step;
            for (real_t value : values)
                reference << ',' << value;
            reference << '\n';
        }

        EXPECT_EQ(read_text(path), reference.str());
        std::filesystem::remove_all(dir);
    }

} // namespace
