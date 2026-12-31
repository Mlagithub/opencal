#include <OpenCAL/interfaces/IStabilitySweep.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <gtest/gtest.h>

#ifdef OPENCAL_ENABLE_MPI
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#endif

#include <cstdint>
#include <memory>

namespace opencal::scheme
{
    namespace
    {

        constexpr std::uint64_t kInjectedMask = 0x10u;
        constexpr core::Index kInjectedStep = 2;
        constexpr core::Index kIntervalTen = 10;
        constexpr core::Index kExpectedCheckStep = 9;
        constexpr int kMaxAttempts = 40;

        class ScriptedStabilitySweep final : public core::IStabilitySweep
        {
          public:
            void execute(const core::StepContext &context) override
            {
                mask_ = inject_ && context.step == inject_step_ ? kInjectedMask : 0;
            }

            std::uint64_t last_error_mask() const override
            {
                return mask_;
            }
            void reset_error_mask() override
            {
                mask_ = 0;
            }

            bool inject_ = false;
            core::Index inject_step_ = kInjectedStep;

          private:
            std::uint64_t mask_ = 0;
        };

        struct StabilityOutcome
        {
            int attempts = 0;
            core::Index exit_step = 0;
            bool completed = true;
            std::uint64_t crash_mask = 0;
            int crash_calls = 0;
            int rollback_calls = 0;
            core::Index handler_step = 0;
            bool stability_failed = false;
        };

        StabilityOutcome run_until_rejected(bool mpi_enabled, core::Index interval,
                                            bool inject_error)
        {
            pipeline::PerformanceRegistry perf;
            PdfScheme scheme(perf);

            auto sweep = std::make_shared<ScriptedStabilitySweep>();
            sweep->inject_ = inject_error;
            sweep->inject_step_ = kInjectedStep;
            scheme.add_sweep(SweepPhase::InnerCollision, sweep, "scripted-stability");
            scheme.set_mpi_enabled(mpi_enabled);
            scheme.set_stability_check_interval(interval);

            StabilityOutcome outcome;
            scheme.set_crash_handler(
                [&](std::uint64_t mask)
                {
                    ++outcome.crash_calls;
                    outcome.crash_mask = mask;
                    outcome.handler_step = scheme.step_index();
                });
            scheme.set_rollback_handler([&]() { ++outcome.rollback_calls; });

            for (int attempt = 0; attempt < kMaxAttempts; ++attempt)
            {
                outcome.attempts = attempt + 1;
                for (StepStage stage : scheme.schedule().stages())
                {
                    scheme.execute(stage,
                                   core::StepContext{scheme.current_parity(), scheme.step_index()});
                }
                if (!scheme.step_completed())
                {
                    outcome.completed = false;
                    outcome.exit_step = scheme.step_index();
                    outcome.stability_failed = scheme.stability_failed();
                    return outcome;
                }
            }
            outcome.exit_step = scheme.step_index();
            return outcome;
        }

        TEST(PdfStability, SingleRankLocalErrorStopsImmediately)
        {
            const StabilityOutcome outcome = run_until_rejected(/*mpi_enabled=*/false, kIntervalTen,
                                                                /*inject_error=*/true);

            EXPECT_FALSE(outcome.completed);
            EXPECT_EQ(outcome.attempts, static_cast<int>(kInjectedStep + 1));
            EXPECT_EQ(outcome.exit_step, kInjectedStep);
            EXPECT_EQ(outcome.crash_calls, 1);
            EXPECT_EQ(outcome.crash_mask, kInjectedMask);
            EXPECT_EQ(outcome.rollback_calls, 1);
            EXPECT_EQ(outcome.handler_step, kInjectedStep);
            EXPECT_TRUE(outcome.stability_failed);
        }

#ifdef OPENCAL_ENABLE_MPI

        namespace
        {

            const communication::MpiGuard &ensure_mpi()
            {
                static communication::MpiEnvironment environment;
                return communication::MpiGuard::instance();
            }

            void expect_agreed_rejection(const StabilityOutcome &outcome, int expected_attempts,
                                         core::Index expected_step)
            {
                EXPECT_FALSE(outcome.completed);
                EXPECT_EQ(outcome.attempts, expected_attempts);
                EXPECT_EQ(outcome.exit_step, expected_step);
                EXPECT_EQ(outcome.crash_calls, 1);
                EXPECT_EQ(outcome.crash_mask, kInjectedMask);
                EXPECT_EQ(outcome.rollback_calls, 1);
                EXPECT_EQ(outcome.handler_step, expected_step);
                EXPECT_TRUE(outcome.stability_failed);
            }

        } // namespace

        TEST(MpiStability, NonCheckStepFailureWaitsForCollectiveCheck)
        {
            const auto &mpi = ensure_mpi();
            if (mpi.size() != 2)
                GTEST_SKIP() << "run this case through mpiexec -n 2";

            const StabilityOutcome outcome = run_until_rejected(/*mpi_enabled=*/true, kIntervalTen,
                                                                /*inject_error=*/mpi.rank() == 1);

            communication::global_barrier();
            expect_agreed_rejection(outcome, static_cast<int>(kIntervalTen), kExpectedCheckStep);
        }

        TEST(MpiStability, IntervalAtMostOneReducesEveryStep)
        {
            const auto &mpi = ensure_mpi();
            if (mpi.size() != 2)
                GTEST_SKIP() << "run this case through mpiexec -n 2";

            for (const core::Index interval : {core::Index{0}, core::Index{1}})
            {
                SCOPED_TRACE(static_cast<unsigned long long>(interval));
                const StabilityOutcome outcome =
                    run_until_rejected(/*mpi_enabled=*/true, interval,
                                       /*inject_error=*/mpi.rank() == 1);
                communication::global_barrier();
                expect_agreed_rejection(outcome, static_cast<int>(kInjectedStep + 1),
                                        kInjectedStep);
            }
        }

        namespace
        {

            bool execute_one_step(PdfScheme &scheme)
            {
                for (StepStage stage : scheme.schedule().stages())
                {
                    scheme.execute(stage,
                                   core::StepContext{scheme.current_parity(), scheme.step_index()});
                }
                return scheme.step_completed();
            }

        } // namespace

        TEST(MpiStability, RestoreClearsPendingErrorMask)
        {
            const auto &mpi = ensure_mpi();
            if (mpi.size() != 2)
                GTEST_SKIP() << "run this case through mpiexec -n 2";

            pipeline::PerformanceRegistry perf;
            PdfScheme scheme(perf);
            auto sweep = std::make_shared<ScriptedStabilitySweep>();
            sweep->inject_ = mpi.rank() == 1;
            sweep->inject_step_ = kInjectedStep;
            scheme.add_sweep(SweepPhase::InnerCollision, sweep, "scripted-stability");
            scheme.set_mpi_enabled(true);
            scheme.set_stability_check_interval(kIntervalTen);

            int crash_calls = 0;
            int rollback_calls = 0;
            scheme.set_crash_handler([&](std::uint64_t) { ++crash_calls; });
            scheme.set_rollback_handler([&]() { ++rollback_calls; });

            for (int step = 0; step < static_cast<int>(kInjectedStep) + 1; ++step)
                ASSERT_TRUE(execute_one_step(scheme));

            // 恢复后旧错误掩码不能跨重启进入下一次集合判定。
            sweep->inject_ = false;
            scheme.set_clock(kInjectedStep, scheme.current_parity());
            for (int step = 0; step < static_cast<int>(kIntervalTen); ++step)
                ASSERT_TRUE(execute_one_step(scheme));

            communication::global_barrier();
            EXPECT_EQ(scheme.step_index(), kInjectedStep + kIntervalTen);
            EXPECT_EQ(crash_calls, 0);
            EXPECT_EQ(rollback_calls, 0);
            EXPECT_FALSE(scheme.stability_failed());
        }

        TEST(MpiStability, FlushPendingFailureReportsStabilityFailure)
        {
            const auto &mpi = ensure_mpi();
            if (mpi.size() != 2)
                GTEST_SKIP() << "run this case through mpiexec -n 2";

            pipeline::PerformanceRegistry perf;
            PdfScheme scheme(perf);
            auto sweep = std::make_shared<ScriptedStabilitySweep>();
            sweep->inject_ = mpi.rank() == 1;
            sweep->inject_step_ = kInjectedStep;
            scheme.add_sweep(SweepPhase::InnerCollision, sweep, "scripted-stability");
            scheme.set_mpi_enabled(true);
            scheme.set_stability_check_interval(kIntervalTen);

            int crash_calls = 0;
            int rollback_calls = 0;
            scheme.set_crash_handler([&](std::uint64_t) { ++crash_calls; });
            scheme.set_rollback_handler([&]() { ++rollback_calls; });

            // The injected error stays pending because the check interval is
            // ten steps; forcing the reduction must report it and mark the
            // scheme as stability-failed so the driver reports Diverged.
            for (int step = 0; step < static_cast<int>(kInjectedStep) + 1; ++step)
                ASSERT_TRUE(execute_one_step(scheme));
            EXPECT_FALSE(scheme.flush_pending_stability());
            EXPECT_TRUE(scheme.stability_failed());
            EXPECT_EQ(crash_calls, 1);
            EXPECT_EQ(rollback_calls, 1);

            // A later clean step and reduction clear the flag.
            sweep->inject_ = false;
            ASSERT_TRUE(execute_one_step(scheme));
            EXPECT_TRUE(scheme.flush_pending_stability());
            EXPECT_FALSE(scheme.stability_failed());
        }

        TEST(MpiStability, RestoreResetsCheckCadence)
        {
            const auto &mpi = ensure_mpi();
            if (mpi.size() != 2)
                GTEST_SKIP() << "run this case through mpiexec -n 2";

            pipeline::PerformanceRegistry perf;
            PdfScheme scheme(perf);
            auto sweep = std::make_shared<ScriptedStabilitySweep>();
            scheme.add_sweep(SweepPhase::InnerCollision, sweep, "scripted-stability");
            scheme.set_mpi_enabled(true);
            scheme.set_stability_check_interval(kIntervalTen);

            StabilityOutcome outcome;
            scheme.set_crash_handler(
                [&](std::uint64_t mask)
                {
                    ++outcome.crash_calls;
                    outcome.crash_mask = mask;
                    outcome.handler_step = scheme.step_index();
                });
            scheme.set_rollback_handler([&]() { ++outcome.rollback_calls; });

            for (int step = 0; step < static_cast<int>(kInjectedStep) + 1; ++step)
                ASSERT_TRUE(execute_one_step(scheme));

            // 恢复后检查节拍从零开始：注入发生在恢复后的第一步，应在完整的
            // 第 10 次尝试时才进入集合检查，而不是沿用恢复前的计数提前检查。
            scheme.set_clock(kInjectedStep, scheme.current_parity());
            sweep->inject_ = mpi.rank() == 1;
            sweep->inject_step_ = kInjectedStep;
            for (int attempt = 0; attempt < kMaxAttempts; ++attempt)
            {
                outcome.attempts = attempt + 1;
                if (!execute_one_step(scheme))
                {
                    outcome.completed = false;
                    outcome.exit_step = scheme.step_index();
                    outcome.stability_failed = scheme.stability_failed();
                    break;
                }
            }

            communication::global_barrier();
            expect_agreed_rejection(outcome, static_cast<int>(kIntervalTen),
                                    kInjectedStep + kIntervalTen - 1);
        }

#endif // OPENCAL_ENABLE_MPI

    } // namespace
} // namespace opencal::scheme
