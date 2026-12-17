#include <OpenCAL/pipeline/driver.hpp>

#include <OpenCAL/io/logger.hpp>

namespace opencal::pipeline {

StepOutcome Driver::execute_step(core::IStepScheme& scheme)
{
    const int parity = scheme.current_parity();
    {
        ScopedStepTimer step_timer(perf_registry_);
        // The driver is the only place that turns a schedule into calls: a
        // step is exactly the scheme's declared stages, in order.
        for (StepStage stage : scheme.schedule().stages())
            scheme.execute(stage, core::span<const core::Index>{}, parity);
    }

    // A rejected Swap has no committed state to publish, but it can still be
    // the step that detected divergence.
    if (!scheme.step_completed()) {
        if (diverged()) {
            OPENCAL_ERROR("DIVERGED at step ", static_cast<long long>(step_));
            return {false, StopReason::Diverged};
        }
        if (converged()) {
            OPENCAL_INFO("Converged at step ", static_cast<long long>(step_));
            return {false, StopReason::Converged};
        }
        return {false, StopReason::None};
    }

    step_ = scheme.step_index();
    parity_ = scheme.current_parity();
    notify_observers(step_, parity_);

    if (diverged()) {
        OPENCAL_ERROR("DIVERGED at step ", static_cast<long long>(step_));
        return {true, StopReason::Diverged};
    }
    if (converged()) {
        OPENCAL_INFO("Converged at step ", static_cast<long long>(step_));
        return {true, StopReason::Converged};
    }
    return {true, StopReason::None};
}

void Driver::notify_observers(core::Index step, int parity)
{
    // 先筛出本步真正要执行的观察器，再按它们声明的宿主数据需求触发抓取。
    // 全网格 D2H 是每步最大的固定开销：步上没有观察器命中，或命中的观察器
    // 只读设备侧计数器（如 PerformanceObserver）时，传输没有任何读者，
    // 无条件执行会让采样间隔形同虚设。
    std::vector<core::IObserver*> scheduled;
    scheduled.reserve(observers_.size());
    bool need_macro = false;
    bool need_pdf = false;
    for (auto& obs : observers_) {
        if (!obs->should_execute(step))
            continue;
        need_macro = need_macro || obs->needs_host_macro();
        need_pdf = need_pdf || obs->needs_host_pdf();
        scheduled.push_back(obs.get());
    }

    // GPU backends use this to fetch host state before observers read it.
    if (need_macro && pre_observer_cb_) {
        OPENCAL_TRACE("Driver: invoking pre-observer D2H callback (step=",
                      static_cast<long long>(step), ")");
        pre_observer_cb_();
    }

    // PDF 的抓取仍发生在第一个声明需要它的观察器之前：负载远大于宏观场，
    // 且只在真正读分布函数的观察器命中时才值得传输。
    bool pdf_fetched = false;
    for (auto* obs : scheduled) {
        if (!pdf_fetched && need_pdf && pdf_fetch_enabled_ && pdf_fetch_cb_ &&
            obs->needs_host_pdf()) {
            pdf_fetch_cb_();
            pdf_fetched = true;
        }
        obs->process(step, parity);
    }
}

} // namespace opencal::pipeline
