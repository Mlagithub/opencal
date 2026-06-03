#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <OpenCAL/lbm/domain/index_lists.hpp>
#include <OpenCAL/lbm/dynamics/interface.hpp>
#include <OpenCAL/lbm/boundaries/interface.hpp>
#include <vector>
#include <OpenCAL/lbm/observers/interface.hpp>

namespace opencal::lbm::pipeline {

/**
 * @brief Coordinates the main LBM iteration loop.
 * 
 * Orchestrates the execution of dynamics (collision + stream) and boundary conditions.
 */
class Scheduler {
public:
    Scheduler(domain::IndexLists& indices, dynamics::IDynamics& dynamics)
        : indices_(indices), dynamics_(dynamics), current_parity_(0), step_(0) {}

    void add_boundary(boundaries::IBoundaryProcessor* bc, domain::NodeFlag flag) {
        boundaries_.push_back({bc, flag});
    }

    void add_observer(observers::IObserver* observer) {
        observers_.push_back(observer);
    }

    void execute_step() {
        // 1. Execute Collision & Streaming on the bulk fluid
        dynamics_.collide_and_stream_batch(indices_.fluid(), current_parity_);

        // 2. Execute Boundary Conditions
        for (auto& [bc, flag] : boundaries_) {
            switch (flag) {
                case domain::NodeFlag::SOLID_BOUNCE_BACK:
                    bc->process_batch(indices_.solid_bounce_back(), current_parity_);
                    break;
                case domain::NodeFlag::INLET_ZOUHE:
                    bc->process_batch(indices_.inlet_zouhe(), current_parity_);
                    break;
                case domain::NodeFlag::OUTLET_CONVECTIVE:
                    bc->process_batch(indices_.outlet_convective(), current_parity_);
                    break;
                default:
                    break;
            }
        }

        // 3. Ping-pong buffer flip
        current_parity_ = 1 - current_parity_;
        
        // 4. Run Observers
        for (auto* obs : observers_) {
            obs->process(step_);
        }

        step_++;
    }

    core::Index get_step() const { return step_; }
    int get_parity() const { return current_parity_; }

private:
    domain::IndexLists& indices_;
    dynamics::IDynamics& dynamics_;
    std::vector<std::pair<boundaries::IBoundaryProcessor*, domain::NodeFlag>> boundaries_;
    std::vector<observers::IObserver*> observers_;
    
    int current_parity_;
    core::Index step_;
};

} // namespace opencal::lbm::pipeline
