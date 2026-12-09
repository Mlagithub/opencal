#pragma once
// ============================================================================
//  termination.hpp — the single converged/diverged decision
// ============================================================================
//
//  The driver owns exactly one TerminationStrategy.  A representation without
//  a convergence monitor installs a plain divergence probe; a representation
//  with a monitor installs the monitor as an observer and registers it here.
//  The run loop never inspects representation-specific state.

#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/observers/statistics_convergence_monitor.hpp>

#include <functional>
#include <memory>

namespace opencal::pipeline {

class TerminationStrategy
{
public:
    void set_convergence_monitor(
        std::shared_ptr<observers::ConvergenceMonitor> monitor)
    {
        convergence_ = std::move(monitor);
    }

    void set_statistics_monitor(
        std::shared_ptr<observers::StatisticsConvergenceMonitor> monitor)
    {
        statistics_ = std::move(monitor);
    }

    void set_divergence_probe(std::function<bool()> probe)
    {
        divergence_probe_ = std::move(probe);
    }

    /// Generic predicates, used by callers that only have callbacks.
    void set_predicates(std::function<bool()> converged,
                        std::function<bool()> diverged)
    {
        converged_predicate_ = std::move(converged);
        diverged_predicate_ = std::move(diverged);
    }

    bool converged() const
    {
        return (convergence_ && convergence_->has_converged()) ||
               (statistics_ && statistics_->has_converged()) ||
               (converged_predicate_ && converged_predicate_());
    }

    bool diverged() const
    {
        return (convergence_ && convergence_->has_diverged()) ||
               (divergence_probe_ && divergence_probe_()) ||
               (diverged_predicate_ && diverged_predicate_());
    }

private:
    std::shared_ptr<observers::ConvergenceMonitor> convergence_;
    std::shared_ptr<observers::StatisticsConvergenceMonitor> statistics_;
    std::function<bool()> divergence_probe_;
    std::function<bool()> converged_predicate_;
    std::function<bool()> diverged_predicate_;
};

} // namespace opencal::pipeline
