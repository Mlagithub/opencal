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
    // GPU backends use this to fetch host state before observers read it.
    if (pre_observer_cb_) {
        OPENCAL_TRACE("Driver: invoking pre-observer D2H callback (step=",
                      static_cast<long long>(step), ")");
        pre_observer_cb_();
    }

    bool pdf_fetched = false;
    for (auto& obs : observers_) {
        if (!obs->should_execute(step))
            continue;
        if (!pdf_fetched && pdf_fetch_enabled_ && pdf_fetch_cb_ &&
            obs->needs_host_pdf()) {
            pdf_fetch_cb_();
            pdf_fetched = true;
        }
        obs->process(step, parity);
    }
}

} // namespace opencal::pipeline
