#pragma once
// ============================================================================
//  observation_plan.hpp — one cold-path collection of every observer
// ============================================================================
//
//  Observers have three sources: the user's `Execution.Observers`, the
//  representation builder (lattice-typed probes), and infrastructure such as
//  the field snapshot / convergence monitors.  They all land in one plan;
//  `install()` is the single place that hands them to the Driver.
//
//  The plan is a cold-path object.  Scheme builders only append; the run loop
//  never sees it.

#include <OpenCAL/pipeline/driver.hpp>

#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/observers/statistics_convergence_monitor.hpp>

#include <cstddef>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace opencal::pipeline {

class ObservationPlan
{
public:
    struct Entry
    {
        std::shared_ptr<core::IObserver> observer;
        core::Index interval = 0;
    };

    /// Append an observer.  `interval > 0` overrides the observer's own
    /// interval, matching ObserverFactoryArgs semantics.
    void add(std::shared_ptr<core::IObserver> observer,
             core::Index interval = 0)
    {
        if (!observer)
            return;
        entries_.push_back({std::move(observer), interval});
    }

    /// Register a steady-state monitor: it runs as an observer and feeds the
    /// termination decision.
    void add_convergence_monitor(
        std::shared_ptr<observers::ConvergenceMonitor> monitor,
        core::Index interval)
    {
        if (!monitor)
            return;
        add(monitor, interval);
        convergence_ = std::move(monitor);
    }

    void add_statistics_monitor(
        std::shared_ptr<observers::StatisticsConvergenceMonitor> monitor,
        core::Index interval)
    {
        if (!monitor)
            return;
        add(monitor, interval);
        statistics_ = std::move(monitor);
    }

    /// Divergence probe for representations without a convergence monitor.
    void set_divergence_probe(std::function<bool()> probe)
    {
        divergence_probe_ = std::move(probe);
    }

    /// Hand the whole plan to the driver: observers first, then the
    /// termination inputs.  Called once, after compilation.
    void install(Driver &driver)
    {
        for (auto &entry : entries_)
            driver.add_observer(entry.observer, entry.interval);
        if (convergence_)
            driver.set_convergence_monitor(convergence_);
        if (statistics_)
            driver.set_statistics_monitor(statistics_);
        if (divergence_probe_)
            driver.set_divergence_probe(divergence_probe_);
    }

    bool empty() const { return entries_.empty(); }
    std::size_t size() const { return entries_.size(); }

private:
    std::vector<Entry> entries_;
    std::shared_ptr<observers::ConvergenceMonitor> convergence_;
    std::shared_ptr<observers::StatisticsConvergenceMonitor> statistics_;
    std::function<bool()> divergence_probe_;
};

} // namespace opencal::pipeline
