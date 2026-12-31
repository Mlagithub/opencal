#include <OpenCAL/pipeline/driver.hpp>

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <stdexcept>

namespace opencal::pipeline
{

    StepOutcome Driver::execute_step(core::IStepScheme &scheme)
    {
        if (!levels_.empty())
            return execute_hierarchy_step();

        const core::StepContext context{scheme.current_parity(), scheme.step_index(), /*level=*/0,
                                        core::TileRange{}};
        {
            ScopedStepTimer step_timer(perf_registry_);
            // The driver is the only place that turns a schedule into calls: a
            // step is exactly the scheme's declared stages, in order.
            for (StepStage stage : scheme.schedule().stages())
                scheme.execute(stage, context);
        }

        // A rejected Swap has no committed state to publish, but it can still be
        // the step that detected divergence.
        if (!scheme.step_completed())
        {
            if (scheme.stability_failed() || diverged())
            {
                OPENCAL_ERROR("DIVERGED at step ", static_cast<long long>(step_));
                return {false, StopReason::Diverged, RunStatus::Diverged};
            }
            if (converged())
            {
                OPENCAL_INFO("Converged at step ", static_cast<long long>(step_));
                return {false, StopReason::Converged, RunStatus::Converged};
            }
            return {false, StopReason::None, RunStatus::StepRejected};
        }

        // A deferred cross-rank stability reduction must run before anything
        // publishes this step (observers, snapshots, checkpoints), otherwise an
        // error found on a non-check step could reach the output set unnoticed.
        // The reduction is collective, so it is only paid on steps that actually
        // schedule an observer.
        if (has_scheduled_observer(scheme.step_index()) && !scheme.flush_pending_stability())
        {
            // A failed reduction means the reduced stability mask was non-zero:
            // that is a numerical divergence, not a rejected input.
            OPENCAL_ERROR("DIVERGED at step ", static_cast<long long>(scheme.step_index()));
            return {false, StopReason::Diverged, RunStatus::Diverged};
        }

        step_ = scheme.step_index();
        parity_ = scheme.current_parity();
        notify_observers(step_, parity_);

        if (diverged())
        {
            OPENCAL_ERROR("DIVERGED at step ", static_cast<long long>(step_));
            return {true, StopReason::Diverged, RunStatus::Diverged};
        }
        if (converged())
        {
            OPENCAL_INFO("Converged at step ", static_cast<long long>(step_));
            return {true, StopReason::Converged, RunStatus::Converged};
        }
        return {true, StopReason::None, RunStatus::Completed};
    }

    void Driver::configure_levels(const domain::BlockForest &forest,
                                  std::vector<LevelSchemeBinding> levels,
                                  std::function<void()> synchronize,
                                  std::function<void()> before_coarse_step,
                                  std::function<void(int, int, int)> before_substep)
    {
        ASSERT_ENSURE(!forest.blocks().empty(), ConfigValidationFailed, "Driver",
                      "a level hierarchy needs at least one block in the forest");
        ASSERT_ENSURE(!levels.empty(), ConfigValidationFailed, "Driver",
                      "a level hierarchy needs at least one scheme binding");

        std::vector<int> forest_levels;
        forest_levels.reserve(forest.blocks().size());
        for (const auto &block : forest.blocks())
            forest_levels.push_back(block->level());
        std::sort(forest_levels.begin(), forest_levels.end());
        forest_levels.erase(std::unique(forest_levels.begin(), forest_levels.end()),
                            forest_levels.end());

        ASSERT_ENSURE(!forest_levels.empty() && forest_levels.front() == 0, ConfigValidationFailed,
                      "Driver", "the level hierarchy must include coarse level 0");
        for (std::size_t index = 1; index < forest_levels.size(); ++index)
            ASSERT_ENSURE(forest_levels[index] == forest_levels[index - 1] + 1,
                          ConfigValidationFailed, "Driver",
                          "the level hierarchy must use contiguous refinement levels");
        ASSERT_ENSURE(forest_levels.back() <= 30, ConfigValidationFailed, "Driver",
                      "the level hierarchy depth exceeds the supported range");

        std::sort(levels.begin(), levels.end(),
                  [](const LevelSchemeBinding &left, const LevelSchemeBinding &right)
                  { return left.level < right.level; });
        ASSERT_ENSURE(levels.size() == forest_levels.size(), ConfigValidationFailed, "Driver",
                      "every level in the forest needs exactly one scheme binding");
        for (std::size_t index = 0; index < levels.size(); ++index)
        {
            ASSERT_ENSURE(levels[index].scheme != nullptr, ConfigValidationFailed, "Driver",
                          "a level scheme binding must not be null");
            ASSERT_ENSURE(levels[index].level == forest_levels[index], ConfigValidationFailed,
                          "Driver",
                          "scheme bindings disagree with the levels present in the forest");
        }

        levels_.clear();
        levels_.reserve(levels.size());
        level_clocks_.clear();
        level_clocks_.reserve(levels.size());
        for (const LevelSchemeBinding &binding : levels)
        {
            levels_.push_back(LevelPlan{binding.level, binding.scheme});
            level_clocks_.push_back(core::LevelClock{binding.level, binding.scheme->step_index(),
                                                     binding.scheme->current_parity()});
        }
        level_sync_ = std::move(synchronize);
        level_before_coarse_ = std::move(before_coarse_step);
        level_before_substep_ = std::move(before_substep);
        level_sync_pending_ = true;
        step_ = level_clocks_.front().step;
        parity_ = level_clocks_.front().parity;
    }

    void Driver::set_level_clocks(const std::vector<core::LevelClock> &clocks)
    {
        ASSERT_ENSURE(!levels_.empty(), ConfigValidationFailed, "Driver",
                      "level clocks require a configured level hierarchy");
        ASSERT_ENSURE(clocks.size() == levels_.size(), ConfigValidationFailed, "Driver",
                      "restored level clock count disagrees with the configured hierarchy");
        for (std::size_t index = 0; index < clocks.size(); ++index)
        {
            ASSERT_ENSURE(clocks[index].level == levels_[index].level, ConfigValidationFailed,
                          "Driver",
                          "restored level clock identity disagrees with the configured hierarchy");
            ASSERT_ENSURE(clocks[index].parity == 0 || clocks[index].parity == 1,
                          ConfigValidationFailed, "Driver", "restored level parity must be 0 or 1");
        }

        for (std::size_t index = 0; index < clocks.size(); ++index)
        {
            levels_[index].scheme->set_clock(clocks[index].step, clocks[index].parity);
            level_clocks_[index] = clocks[index];
        }
        // A snapshot is taken at a coarse sync point, so the restored state
        // already has synchronised interfaces; only step zero still needs the
        // initial exchange before its first advance.
        level_sync_pending_ = level_clocks_.front().step == 0;
        step_ = level_clocks_.front().step;
        parity_ = level_clocks_.front().parity;
    }

    void Driver::restore_level_clocks(const std::vector<core::LevelClock> &clocks)
    {
        set_level_clocks(clocks);
        for (const LevelPlan &plan : levels_)
            plan.scheme->state_restored();
    }

    bool Driver::run_scheme_step(core::IStepScheme &scheme, int level)
    {
        const core::StepContext context{scheme.current_parity(), scheme.step_index(), level,
                                        core::TileRange{}};
        for (StepStage stage : scheme.schedule().stages())
            scheme.execute(stage, context);
        return scheme.step_completed();
    }

    StepOutcome Driver::execute_hierarchy_step()
    {
        bool completed = true;
        {
            ScopedStepTimer step_timer(perf_registry_);
            if (level_sync_pending_)
            {
                if (level_sync_)
                    level_sync_();
                level_sync_pending_ = false;
            }
            if (level_before_coarse_)
                level_before_coarse_();
            for (const LevelPlan &plan : levels_)
            {
                const core::Index substeps = core::Index(1) << static_cast<unsigned>(plan.level);
                for (core::Index substep = 0; substep < substeps; ++substep)
                {
                    // A fine substep starts from the coarse state at its own
                    // physical time: substep k starts at k/substeps of the
                    // coarse step, so the last substep ends exactly where the
                    // coarse level is.  Starting one half-step ahead instead
                    // would add an extra coarse increment to every fine
                    // substep (a uniform body force would accelerate the fine
                    // interface by half a step per step).
                    if (plan.level > 0 && level_before_substep_)
                        level_before_substep_(plan.level, static_cast<int>(substep),
                                              static_cast<int>(substeps));
                    if (!run_scheme_step(*plan.scheme, plan.level))
                    {
                        completed = false;
                        break;
                    }
                }
                if (!completed)
                    break;
            }
            if (completed && level_sync_)
                level_sync_();
        }

        for (std::size_t index = 0; index < levels_.size(); ++index)
        {
            const LevelPlan &plan = levels_[index];
            level_clocks_[index] = core::LevelClock{plan.level, plan.scheme->step_index(),
                                                    plan.scheme->current_parity()};
        }

        if (!completed)
        {
            bool stability_failed = false;
            for (const LevelPlan &plan : levels_)
                stability_failed = stability_failed || plan.scheme->stability_failed();
            if (stability_failed || diverged())
            {
                OPENCAL_ERROR("DIVERGED at step ", static_cast<long long>(step_));
                return {false, StopReason::Diverged, RunStatus::Diverged};
            }
            if (converged())
            {
                OPENCAL_INFO("Converged at step ", static_cast<long long>(step_));
                return {false, StopReason::Converged, RunStatus::Converged};
            }
            return {false, StopReason::None, RunStatus::StepRejected};
        }

        // Every level must reduce its deferred stability mask before the step
        // is published: a fine level that only checks every N steps would
        // otherwise hand an unreduced state to the observers and the checkpoint.
        if (has_scheduled_observer(level_clocks_.front().step))
        {
            for (const LevelPlan &plan : levels_)
            {
                if (!plan.scheme->flush_pending_stability())
                {
                    // The reduced mask was non-zero: report the numerical
                    // divergence rather than an unclassified rejected step.
                    OPENCAL_ERROR("DIVERGED at step ",
                                  static_cast<long long>(level_clocks_.front().step));
                    return {false, StopReason::Diverged, RunStatus::Diverged};
                }
            }
        }

        step_ = level_clocks_.front().step;
        parity_ = level_clocks_.front().parity;
        notify_observers(step_, parity_);

        if (diverged())
        {
            OPENCAL_ERROR("DIVERGED at step ", static_cast<long long>(step_));
            return {true, StopReason::Diverged, RunStatus::Diverged};
        }
        if (converged())
        {
            OPENCAL_INFO("Converged at step ", static_cast<long long>(step_));
            return {true, StopReason::Converged, RunStatus::Converged};
        }
        return {true, StopReason::None, RunStatus::Completed};
    }

    bool Driver::has_scheduled_observer(core::Index step) const
    {
        for (const auto &obs : observers_)
        {
            if (obs->should_execute(step))
                return true;
        }
        return false;
    }

    void Driver::notify_observers(core::Index step, int parity)
    {
        // 先筛出本步真正要执行的观察器，再按它们声明的宿主数据需求触发抓取。
        // 全网格 D2H 是每步最大的固定开销：步上没有观察器命中，或命中的观察器
        // 只读设备侧计数器（如 PerformanceObserver）时，传输没有任何读者，
        // 无条件执行会让采样间隔形同虚设。
        std::vector<core::IObserver *> scheduled;
        scheduled.reserve(observers_.size());
        std::vector<core::SamplingRequest> partial_requests;
        bool need_full_macro = false;
        bool need_pdf = false;
        for (auto &obs : observers_)
        {
            if (!obs->should_execute(step))
                continue;
            if (obs->needs_host_macro())
            {
                core::SamplingRequest request = obs->sampling_request();
                if (request.kind == core::SamplingKind::Nodes ||
                    request.kind == core::SamplingKind::Box)
                {
                    partial_requests.push_back(std::move(request));
                }
                else if (request.kind != core::SamplingKind::None)
                {
                    need_full_macro = true;
                }
            }
            need_pdf = need_pdf || obs->needs_host_pdf();
            scheduled.push_back(obs.get());
        }

        // GPU backends fetch full fields only when required; sparse probe
        // steps use the partial callback so they transfer only target nodes.
        if (need_full_macro && pre_observer_cb_)
        {
            OPENCAL_TRACE("Driver: invoking pre-observer full D2H callback (step=",
                          static_cast<long long>(step), ")");
            pre_observer_cb_();
        }
        else if (!partial_requests.empty())
        {
            if (partial_macro_fetch_cb_)
            {
                OPENCAL_TRACE(
                    "Driver: invoking partial D2H callback (step=", static_cast<long long>(step),
                    ", requests=", partial_requests.size(), ")");
                partial_macro_fetch_cb_(core::span<const core::SamplingRequest>(
                    partial_requests.data(), partial_requests.size()));
            }
            else if (pre_observer_cb_)
            {
                pre_observer_cb_();
            }
        }

        // PDF 的抓取仍发生在第一个声明需要它的观察器之前：负载远大于宏观场，
        // 且只在真正读分布函数的观察器命中时才值得传输。
        bool pdf_fetched = false;
        for (auto *obs : scheduled)
        {
            if (!pdf_fetched && need_pdf && pdf_fetch_enabled_ && pdf_fetch_cb_ &&
                obs->needs_host_pdf())
            {
                pdf_fetch_cb_();
                pdf_fetched = true;
            }
            obs->process(step, parity);
        }
    }

} // namespace opencal::pipeline
