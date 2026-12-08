#include <OpenCAL/pipeline/driver.hpp>

#include <OpenCAL/io/logger.hpp>

namespace opencal::pipeline {

bool Driver::execute_step(core::IStepScheme& scheme)
{
    const int parity = scheme.current_parity();
    {
        ScopedStepTimer step_timer(perf_registry_);
        core::execute_scheduled_step(scheme, core::span<const core::Index>{},
                                     parity);
    }

    if (!scheme.step_completed())
        return false;

    step_ = scheme.step_index();
    parity_ = scheme.current_parity();
    notify_observers(step_, parity_);
    return true;
}

void Driver::notify_observers(core::Index step, int parity)
{
    // GPU backends use this to fetch host state before observers read it.
    if (pre_observer_cb_) {
        OPENCAL_TRACE("Driver: invoking pre-observer D2H callback (step=",
                      static_cast<long long>(step), ")");
        pre_observer_cb_();
    }

    for (auto& obs : observers_) {
        if (obs->should_execute(step))
            obs->process(step, parity);
    }
}

} // namespace opencal::pipeline
