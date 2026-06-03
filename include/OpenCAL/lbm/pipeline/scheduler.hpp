#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <OpenCAL/lbm/core/interfaces/ISweep.hpp>
#include <vector>
#include <memory>
#include <OpenCAL/lbm/observers/interface.hpp>

namespace opencal::lbm::pipeline {

/**
 * @brief Coordinates the main LBM iteration loop.
 * 
 * Orchestrates the execution of sweeps (dynamics, boundaries, halo exchange, etc.).
 */
class Scheduler {
public:
    Scheduler() : current_parity_(0), step_(0) {}

    void add_sweep(std::shared_ptr<core::ISweep> sweep) {
        sweeps_.push_back(sweep);
    }

    void add_observer(observers::IObserver* observer) {
        observers_.push_back(observer);
    }

    void execute_step() {
        // 1. Execute all sweeps in registered order
        for (auto& sweep : sweeps_) {
            sweep->execute(current_parity_, step_);
        }

        // 2. Ping-pong buffer flip
        current_parity_ = 1 - current_parity_;
        
        // 3. Run Observers
        for (auto* obs : observers_) {
            obs->process(step_);
        }

        step_++;
    }

    core::Index get_step() const { return step_; }
    int get_parity() const { return current_parity_; }

private:
    std::vector<std::shared_ptr<core::ISweep>> sweeps_;
    std::vector<observers::IObserver*> observers_;
    
    int current_parity_;
    core::Index step_;
};

} // namespace opencal::lbm::pipeline
