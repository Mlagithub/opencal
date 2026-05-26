#ifndef OPENCAL_CPP_CONTROL_SIMULATION_HPP
#define OPENCAL_CPP_CONTROL_SIMULATION_HPP

#include "../execution/executor.hpp"
#include <memory>
#include <functional>

namespace OpenCAL {

/**
 * @brief Controls the execution of the Cellular Automaton simulation, handling stepping, stopping, and hooks.
 * 
 * @tparam Dim The number of dimensions.
 */
template <std::size_t Dim>
class Simulation {
private:
    std::unique_ptr<Executor<Dim>> executor;
    int current_step;
    bool is_stopped;

    // Optional user-defined hooks
    std::function<bool(int)> stop_condition;
    std::function<void(int)> pre_step_hook;
    std::function<void(int)> post_step_hook;

public:
    explicit Simulation(std::unique_ptr<Executor<Dim>> exec) 
        : executor(std::move(exec)), current_step(0), is_stopped(false) {}

    /**
     * @brief Sets a custom condition that checks if the simulation should stop before the requested steps are completed.
     * @param cond Function returning true if simulation should stop.
     */
    void setStopCondition(std::function<bool(int)> cond) {
        stop_condition = std::move(cond);
    }

    /**
     * @brief Sets a hook to be executed before every simulation step.
     */
    void setPreStepHook(std::function<void(int)> hook) {
        pre_step_hook = std::move(hook);
    }

    /**
     * @brief Sets a hook to be executed after every simulation step.
     */
    void setPostStepHook(std::function<void(int)> hook) {
        post_step_hook = std::move(hook);
    }

    /**
     * @brief Runs the simulation for a specified number of steps, or indefinitely if steps < 0 (until stopped).
     */
    void run(int steps = -1) {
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

            // Run a single step through the executor
            executor->run(1);

            if (post_step_hook) {
                post_step_hook(current_step);
            }

            current_step++;
            step_count++;
        }
    }

    /**
     * @brief Request to stop the simulation from within a hook.
     */
    void stop() {
        is_stopped = true;
    }

    int getCurrentStep() const {
        return current_step;
    }
};

using Simulation1D = Simulation<1>;
using Simulation2D = Simulation<2>;
using Simulation3D = Simulation<3>;

} // namespace OpenCAL

#endif // OPENCAL_CPP_CONTROL_SIMULATION_HPP
