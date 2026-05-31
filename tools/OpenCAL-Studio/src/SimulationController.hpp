#ifndef OPENCAL_STUDIO_SIMULATION_CONTROLLER_HPP
#define OPENCAL_STUDIO_SIMULATION_CONTROLLER_HPP

#include "RenderBuffer.hpp"
#include "IStudioModel.hpp"
#include <thread>
#include <atomic>
#include <memory>
#include <chrono>
#include <iostream>
#include <mutex>

namespace OpenCAL_Studio {

class SimulationController {
public:
    SimulationController(RenderBuffer& rb) 
        : render_buffer(rb), is_running(false), is_paused(true), tps_limit(60), current_step(0)
    {
    }

    ~SimulationController() {
        stop();
    }

    void loadModel(std::unique_ptr<IStudioModel> new_model) {
        bool was_running = is_running;
        if (was_running) {
            stop();
        }

        active_model = std::move(new_model);
        if (active_model) {
            active_model->init();
            active_model->pushRenderData(render_buffer); // Initial render
        }

        if (was_running) {
            start();
        }
        current_step = 0;
    }

    IStudioModel* getModel() const {
        return active_model.get();
    }

    void start() {
        if (is_running) return;
        is_running = true;
        compute_thread = std::thread(&SimulationController::runLoop, this);
    }

    void stop() {
        is_running = false;
        if (compute_thread.joinable()) {
            compute_thread.join();
        }
    }

    void pause() {
        is_paused = true;
    }

    void resume() {
        is_paused = false;
    }
    
    bool isPaused() const {
        return is_paused;
    }
    
    void setTPSLimit(int limit) {
        tps_limit = limit;
    }
    
    int getTPSLimit() const {
        return tps_limit;
    }

    long long getStep() const {
        return current_step;
    }

    void resetStep() {
        current_step = 0;
    }

    void resetModel() {
        std::lock_guard<std::mutex> lock(model_mutex);
        if (active_model) {
            active_model->resetModel();
            current_step = 0;
        }
    }

private:
    void runLoop() {
        while (is_running) {
            if (!is_paused && active_model) {
                auto start_time = std::chrono::steady_clock::now();
                
                {
                    std::lock_guard<std::mutex> lock(model_mutex);
                    // Run 1 step
                    active_model->step();
                    current_step++;

                    // Push render data
                    active_model->pushRenderData(render_buffer);
                }

                // TPS Limiting
                if (tps_limit > 0) {
                    auto end_time = std::chrono::steady_clock::now();
                    int target_ms = 1000 / tps_limit;
                    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();
                    if (elapsed_ms < target_ms) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(target_ms - elapsed_ms));
                    }
                }
            } else {
                {
                    std::lock_guard<std::mutex> lock(model_mutex);
                    if (active_model) {
                        active_model->pushRenderData(render_buffer);
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
    }

    RenderBuffer& render_buffer;
    std::atomic<bool> is_running;
    std::atomic<bool> is_paused;
    std::atomic<int> tps_limit;
    std::atomic<long long> current_step;
    std::thread compute_thread;
    std::mutex model_mutex;

    std::unique_ptr<IStudioModel> active_model;
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_SIMULATION_CONTROLLER_HPP
