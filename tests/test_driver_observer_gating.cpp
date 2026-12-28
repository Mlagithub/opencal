// 观测前宿主数据抓取的门控：只有本步真正执行、且声明需要宿主宏观场的
// 观察器才应触发一次全网格 D2H。
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/observers/performance_observer.hpp>
#include <OpenCAL/pipeline/driver.hpp>

#include <gtest/gtest.h>

#include <memory>

namespace opencal
{
    namespace
    {

        /// 只统计被调用次数的观察器；宿主数据需求完全由构造参数决定，以便把
        /// 门控逻辑与具体观察器的采样实现隔离开。
        class GatingObserver : public core::IObserver
        {
          public:
            GatingObserver(core::Index interval, bool needs_macro, bool needs_pdf = false)
                : interval_(interval), needs_macro_(needs_macro), needs_pdf_(needs_pdf)
            {
            }

            core::Index interval() const override
            {
                return interval_;
            }
            void set_interval(core::Index inv) override
            {
                interval_ = inv;
            }

            bool should_execute(core::Index step) const override
            {
                return interval_ > 0 && (step % interval_ == 0);
            }

            void process(core::Index step, int /*parity*/) const override
            {
                ++processed_;
                last_step_ = step;
            }

            bool needs_host_macro() const override
            {
                return needs_macro_;
            }
            bool needs_host_pdf() const override
            {
                return needs_pdf_;
            }

            int processed() const
            {
                return processed_;
            }
            core::Index last_step() const
            {
                return last_step_;
            }

          private:
            core::Index interval_;
            bool needs_macro_;
            bool needs_pdf_;
            mutable int processed_ = 0;
            mutable core::Index last_step_ = 0;
        };

        /// 复用 PerformanceObserver 真实的 needs_host_macro() 覆写，只替换 process()，
        /// 从而无需装配 PerformanceRegistry 也能观察它在驱动里的调度。
        class CountingPerformanceObserver : public observers::PerformanceObserver
        {
          public:
            void process(core::Index /*step*/, int /*parity*/) const override
            {
                ++processed_;
            }

            int processed() const
            {
                return processed_;
            }

          private:
            mutable int processed_ = 0;
        };

        /// 只递增步计数的最小 scheme；驱动需要的步号与 parity 都由它提供。
        struct BareScheme : core::IStepScheme
        {
            core::StepSchedule schedule_{StepStage::Update, StepStage::Swap};
            core::Index index = 0;

            const core::StepSchedule &schedule() const override
            {
                return schedule_;
            }

            void execute(StepStage stage, core::span<const core::Index> /*nodes*/,
                         int /*parity*/) override
            {
                if (stage == StepStage::Swap)
                    ++index;
            }

            core::Index step_index() const override
            {
                return index;
            }
        };

        constexpr core::Index kSteps = 100;

        /// 记录驱动实际调用了多少次宿主抓取，并跑「初始步 + kSteps 步」的固定序列。
        struct Harness
        {
            pipeline::Driver driver;
            BareScheme scheme;
            int macro_fetches = 0;
            int pdf_fetches = 0;

            Harness()
            {
                driver.set_pre_observer_callback([this] { ++macro_fetches; });
                driver.set_pdf_fetch_callback([this] { ++pdf_fetches; });
            }

            void run()
            {
                driver.observe_initial(scheme.step_index(), 0);
                for (core::Index i = 0; i < kSteps; ++i)
                    driver.execute_step(scheme);
            }
        };

        TEST(DriverObserverGating, HostMacroFetchFollowsUnionOfScheduledNeeds)
        {
            Harness h;
            auto macro_100 = std::make_shared<GatingObserver>(100, /*needs_macro=*/true);
            auto macro_25 = std::make_shared<GatingObserver>(25, /*needs_macro=*/true);
            auto no_macro = std::make_shared<GatingObserver>(1, /*needs_macro=*/false);

            h.driver.add_observer(macro_100);
            h.driver.add_observer(macro_25);
            h.driver.add_observer(no_macro);

            h.run();

            // 命中步为 0、25、50、75、100：每步至多一次抓取，未命中的 96 步不抓。
            EXPECT_EQ(h.macro_fetches, 5);
            EXPECT_EQ(macro_100->processed(), 2);
            EXPECT_EQ(macro_100->last_step(), 100u);
            EXPECT_EQ(macro_25->processed(), 5);
            // 不需要宿主宏的观察器照常每步执行，只是不参与抓取决策。
            EXPECT_EQ(no_macro->processed(), static_cast<int>(kSteps + 1));
        }

        TEST(DriverObserverGating, PerformanceObserverAloneNeverFetchesHostMacro)
        {
            Harness h;
            auto perf = std::make_shared<CountingPerformanceObserver>();
            h.driver.add_observer(perf, /*interval=*/1);

            h.run();

            EXPECT_EQ(perf->processed(), static_cast<int>(kSteps + 1));
            EXPECT_EQ(h.macro_fetches, 0);
        }

        TEST(DriverObserverGating, PdfNeedIsGatedIndependentlyOfMacroNeed)
        {
            Harness h;
            auto pdf_only =
                std::make_shared<GatingObserver>(100, /*needs_macro=*/false, /*needs_pdf=*/true);
            h.driver.add_observer(pdf_only);
            h.driver.enable_pdf_fetch();

            h.run();

            EXPECT_EQ(pdf_only->processed(), 2);
            EXPECT_EQ(h.macro_fetches, 0);
            EXPECT_EQ(h.pdf_fetches, 2);
        }

    } // namespace
} // namespace opencal
