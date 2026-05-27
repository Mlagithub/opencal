#ifndef OPENCAL_CPP_CONTROL_SIMULATION_HPP
#define OPENCAL_CPP_CONTROL_SIMULATION_HPP

#include <memory>
#include <functional>

namespace OpenCAL::Discrete {

/**
 * @brief Controls the execution of the Cellular Automaton simulation, handling stepping, stopping, and hooks.
 * 
 * @tparam Exec The Executor type.
 */
template <typename Exec>
class Simulation {
private:
    std::unique_ptr<Exec> executor;
    int current_step;
    bool is_stopped;

    // Optional user-defined hooks
    std::function<bool(int)> stop_condition;
    std::function<void(int)> pre_step_hook;
    std::function<void(int)> post_step_hook;

public:
    explicit Simulation(std::unique_ptr<Exec> exec) 
        : executor(std::move(exec)), current_step(0), is_stopped(false) {}

    void setStopCondition(std::function<bool(int)> cond) { stop_condition = std::move(cond); }
    void setPreStepHook(std::function<void(int)> hook) { pre_step_hook = std::move(hook); }
    void setPostStepHook(std::function<void(int)> hook) { post_step_hook = std::move(hook); }

    /**
     * @brief Runs the simulation for a specified number of steps, applying the given rules sequentially.
     * 
     * @tparam Rules Variadic template of transition rule functors.
     * @param steps Number of steps to run.
     * @param rules The rules to execute in order.
     */
    template <typename... Rules>
    void run(int steps, Rules&&... rules) {
        if (!executor) return;
        is_stopped = false;

        int step_count = 0;
        while (!is_stopped && (steps < 0 || step_count < steps)) {
            // Check stop condition
            if (stop_condition && stop_condition(current_step)) {
                is_stopped = true;
                break;
            }

            if (pre_step_hook) {
                pre_step_hook(current_step);
            }

            // Helper lambda to execute a single rule and then update substates
            auto exec_single_rule = [&](auto& rule) {
                executor->getModel()->syncBoundaries();
                executor->executeRule(rule);
                executor->getModel()->updateSubstates();
            };

            // Execute all rules in sequence using C++17 fold expression
            (exec_single_rule(rules), ...);

            // Update active cells tracker if present
            auto* tracker = executor->getModel()->getActiveCellsTracker();
            if (tracker) {
                tracker->update();
            }

            if (post_step_hook) {
                post_step_hook(current_step);
            }

            current_step++;
            step_count++;
        }
    }

    void stop() {
        is_stopped = true;
    }

    int getCurrentStep() const {
        return current_step;
    }
};

// Convenience typedefs are no longer generic by Dim because Simulation needs the exact Executor type.
// Users should instantiate via: auto sim = Simulation<OmpExecutor<2>>(std::move(executor));

} // namespace OpenCAL::Discrete

#endif // OPENCAL_CPP_CONTROL_SIMULATION_HPP
