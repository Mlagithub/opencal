#ifndef OPENCAL_STUDIO_PARTICLE_LENIA_MODEL_HPP
#define OPENCAL_STUDIO_PARTICLE_LENIA_MODEL_HPP

#include "../IStudioModel.hpp"
#include <OpenCAL/continuous/models/ParticleLenia.hpp>
#include <vector>
#include <cmath>
#include <random>
#include <iostream>
#include <deque>
#include <mutex>
#include "imgui.h"
#include "../SimulationController.hpp"

namespace OpenCAL_Studio {

class ParticleLeniaModel : public IStudioModel {
public:
    ParticleLeniaModel() 
        : render_particles(true), render_U(false), render_G(true), render_E(false),
          num_particles(200), grid_size(200), extent(15.0f) {
        params.recalculateWeights();
    }

    std::string getModelName() const override {
        return "Particle Lenia";
    }

    std::string getModelDescription() const override {
        return "Continuous, particle-based artificial life-form moving via energy gradients.";
    }

    std::vector<Parameter> getParameters() override {
        std::vector<Parameter> p;
        p.push_back(Parameter::createFloat("Kernel Mu", &params.mu_k, 0.0f, 10.0f));
        p.push_back(Parameter::createFloat("Kernel Sigma", &params.sigma_k, 0.1f, 5.0f));
        p.push_back(Parameter::createFloat("Growth Mu", &params.mu_g, 0.0f, 2.0f));
        p.push_back(Parameter::createFloat("Growth Sigma", &params.sigma_g, 0.01f, 1.0f));
        p.push_back(Parameter::createFloat("Repulsion (c_rep)", &params.c_rep, 0.0f, 5.0f));
        p.push_back(Parameter::createFloat("Time Step (dt)", &params.dt, 0.01f, 1.0f));
        p.push_back(Parameter::createBool("Render Particles", &render_particles));
        p.push_back(Parameter::createBool("Render U Field", &render_U));
        p.push_back(Parameter::createBool("Render Growth Field", &render_G));
        p.push_back(Parameter::createBool("Render Energy Field (E)", &render_E));
        p.push_back(Parameter::createInt("Particle Count", &num_particles, 10, 1000));
        return p;
    }

    void init() override {
        resetModel();
    }

    void resetModel() override {
        state.system.clear();
        {
            std::lock_guard<std::mutex> lock(hist_mutex);
            energy_hist.clear();
            energy_deriv_hist.clear();
        }
        frames_stable = 0;
        
        std::mt19937 gen(42); // Fixed seed for reproducibility
        std::uniform_real_distribution<float> pos_dis(-6.0f, 6.0f);
        
        for (int i = 0; i < num_particles; ++i) {
            OpenCAL::Continuous::Particle<float, 2> p;
            p.pos[0] = pos_dis(gen);
            p.pos[1] = pos_dis(gen);
            state.system.addParticle(p);
        }
    }

    void step() override {
        params.recalculateWeights(); // Update w_k if mu_k or sigma_k changed via UI
        OpenCAL::Models::Continuous::ParticleLenia::Rule<float> rule{&state, &params};
        rule.step();

        float current_e = state.global_energy;
        float d_e = 0.0f;
        
        {
            std::lock_guard<std::mutex> lock(hist_mutex);
            if (!energy_hist.empty()) {
                d_e = current_e - energy_hist.back();
            }
            
            energy_hist.push_back(current_e);
            energy_deriv_hist.push_back(d_e);
            
            if (energy_hist.size() > 500) {
                energy_hist.pop_front();
                energy_deriv_hist.pop_front();
            }
        }
    }

    void pushRenderData(RenderBuffer& buffer) override {
        std::vector<float> float_data(grid_size * grid_size, 0.0f);
        float pixel_size = (2.0f * extent) / grid_size;
        
        const auto& particles = state.system.getParticles();

        if (render_U || render_G || render_E) {
            // Render continuous field (O(Pixels * N))
            #pragma omp parallel for
            for (int py = 0; py < grid_size; ++py) {
                float world_y = -extent + (py + 0.5f) * pixel_size;
                for (int px = 0; px < grid_size; ++px) {
                    float world_x = -extent + (px + 0.5f) * pixel_size;
                    
                    float u_val = 0.0f;
                    float r_val = 0.0f;
                    for (const auto& p : particles) {
                        float dx = world_x - p.pos[0];
                        float dy = world_y - p.pos[1];
                        float r = std::sqrt(dx*dx + dy*dy);
                        
                        float diff_k = r - params.mu_k;
                        u_val += params.w_k * std::exp(-(diff_k * diff_k) / (params.sigma_k * params.sigma_k));
                        
                        if (r < 1.0f) {
                            float diff_r = 1.0f - r;
                            r_val += (params.c_rep / 2.0f) * (diff_r * diff_r);
                        }
                    }

                    int idx = py * grid_size + px;
                    float field_val = 0.0f;
                    
                    float diff_g = u_val - params.mu_g;
                    float g_val = std::exp(-(diff_g * diff_g) / (params.sigma_g * params.sigma_g));
                    
                    if (render_E) {
                        // Thermodynamic Energy Field E = R - G
                        field_val = r_val - g_val; 
                    } else {
                        if (render_U) field_val += u_val;
                        if (render_G) field_val += g_val;
                    }
                    float_data[idx] = field_val; 
                }
            }
        }

        if (render_particles) {
            float particle_radius_world = 0.14f; // approx sqrt(0.02)
            float radius_px = particle_radius_world / pixel_size;
            int r_int = static_cast<int>(std::ceil(radius_px));
            for (const auto& p : particles) {
                int px_exact = static_cast<int>((p.pos[0] + extent) / pixel_size);
                int py_exact = static_cast<int>((p.pos[1] + extent) / pixel_size);
                for (int dy = -r_int; dy <= r_int; ++dy) {
                    for (int dx = -r_int; dx <= r_int; ++dx) {
                        int px = px_exact + dx;
                        int py = py_exact + dy;
                        if (px >= 0 && px < grid_size && py >= 0 && py < grid_size) {
                            float dist_sq = static_cast<float>(dx * dx + dy * dy);
                            if (dist_sq <= radius_px * radius_px) {
                                float_data[py * grid_size + px] = -1.0f; // -1 maps to black in ColorPalette
                            }
                        }
                    }
                }
            }
        }

        buffer.write(float_data, grid_size, grid_size);
    }

    void onImGuiRender(SimulationController* ctrl) override {
        if (ImGui::CollapsingHeader("Energy Analysis", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Auto-Stop on Equilibrium", &auto_stop);
            
            std::lock_guard<std::mutex> lock(hist_mutex);
            if (!energy_hist.empty()) {
                ImGui::Text("Global Energy: %.4f", energy_hist.back());
                // convert deque to array for imgui
                std::vector<float> e_arr(energy_hist.begin(), energy_hist.end());
                std::vector<float> d_arr(energy_deriv_hist.begin(), energy_deriv_hist.end());
                
                ImGui::PlotLines("Energy (U)", e_arr.data(), static_cast<int>(e_arr.size()), 0, nullptr, FLT_MAX, FLT_MAX, ImVec2(0, 80));
                ImGui::PlotLines("dE/dt", d_arr.data(), static_cast<int>(d_arr.size()), 0, nullptr, FLT_MAX, FLT_MAX, ImVec2(0, 80));
                
                // Auto-stop logic (Strict stability check)
                // Require the simulation to have run for a good amount of time before auto-stopping
                if (auto_stop && energy_deriv_hist.size() >= 200) {
                    float max_abs_deriv = 0.0f;
                    int window = 100; // Check over a larger 100-frame window
                    for (size_t i = energy_deriv_hist.size() - window; i < energy_deriv_hist.size(); ++i) {
                        float d = std::abs(energy_deriv_hist[i]);
                        if (d > max_abs_deriv) {
                            max_abs_deriv = d;
                        }
                    }
                    
                    // We require the MAXIMUM derivative in the window to be extremely small
                    // 1e-5f means virtually no change in global potential energy across 100 frames
                    if (max_abs_deriv < 1e-5f) {
                        frames_stable++;
                        if (frames_stable > 60) {
                            ctrl->pause();
                            frames_stable = 0; // reset
                            auto_stop = false; // toggle off so user can resume without instant re-stop
                            std::cout << "[Particle Lenia] Strict Equilibrium detected. Auto-stopped." << std::endl;
                        }
                    } else {
                        frames_stable = 0;
                    }
                }
            }
        }
    }

private:
    OpenCAL::Models::Continuous::ParticleLenia::State<float> state;
    OpenCAL::Models::Continuous::ParticleLenia::Parameters<float> params;
    
    // Toggles
    bool render_particles;
    bool render_U;
    bool render_G;
    bool render_E;

    int num_particles;

    // Rendering params
    int grid_size;
    float extent;

    // Analysis
    std::deque<float> energy_hist;
    std::deque<float> energy_deriv_hist;
    std::mutex hist_mutex; // Protects access to energy_hist and energy_deriv_hist
    bool auto_stop = false;
    int frames_stable = 0;
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_PARTICLE_LENIA_MODEL_HPP
