#ifndef OPENCAL_STUDIO_PARTICLE_LENIA_MODEL_HPP
#define OPENCAL_STUDIO_PARTICLE_LENIA_MODEL_HPP

#include "../IStudioModel.hpp"
#include <OpenCAL/continuous/models/ParticleLenia.hpp>
#include "ColorPalette.hpp"
#include "ParameterDatabase.hpp"
#include <vector>
#include <cmath>
#include <random>
#include <iostream>
#include <fstream>
#include <deque>
#include <mutex>
#include <thread>
#include <atomic>
#include "imgui.h"
#include "../SimulationController.hpp"

namespace OpenCAL_Studio {

class ParticleLeniaModel : public IStudioModel {
public:
    ParticleLeniaModel() 
        : render_particles(true), render_U(false), render_G(true), render_E(false),
          num_particles(200), use_fixed_seed(true), use_embryo_mode(true), grid_size(200), extent(15.0f), center_x(0.0f), center_y(0.0f), substeps(1), evolution_running(false) {
        
        map_elites_grid.resize(20, std::vector<Elite>(20));
    }

    ~ParticleLeniaModel() {
        stopEvolution();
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
        p.push_back(Parameter::createInt("Particle Count", &num_particles, 10, 100000));
        p.push_back(Parameter::createFloat("World Extent", &extent, 10.0f, 200.0f));
        p.push_back(Parameter::createInt("Resolution", &grid_size, 50, 500));
        p.push_back(Parameter::createInt("Substeps per Frame", &substeps, 1, 30));
        return p;
    }

    void init() override {
        std::lock_guard<std::mutex> lock(state_mutex);
        resetModelInternal();
    }

    void resetModel() override {
        std::lock_guard<std::mutex> lock(state_mutex);
        resetModelInternal();
    }

    void resetModelInternal() {
        state.system.clear();
        {
            std::lock_guard<std::mutex> cam_lock(camera_mutex);
            center_x = 0.0f;
            center_y = 0.0f;
            extent = 15.0f;
        }
        {
            std::lock_guard<std::mutex> lock(hist_mutex);
            energy_hist.clear();
            energy_deriv_hist.clear();
        }
        frames_stable = 0;
        
        std::mt19937 gen;
        if (use_fixed_seed) {
            gen.seed(42); // Fixed seed for reproducibility
        } else {
            gen.seed(std::random_device{}()); // Truly random seed
        }
        std::uniform_real_distribution<float> pos_dis(-extent + 2.0f, extent - 2.0f);
        std::normal_distribution<float> embryo_dis(0.0f, 3.0f); // Embryo mode distribution
        
        for (int i = 0; i < num_particles; ++i) {
            OpenCAL::Continuous::Particle<float, 2> p;
            if (use_embryo_mode) {
                p.pos[0] = embryo_dis(gen);
                p.pos[1] = embryo_dis(gen);
            } else {
                p.pos[0] = pos_dis(gen);
                p.pos[1] = pos_dis(gen);
            }
            state.system.addParticle(p);
        }
    }

    void step() override {
        std::lock_guard<std::mutex> lock(state_mutex);
        params.recalculateWeights(); // Update w_k if mu_k or sigma_k changed via UI
        OpenCAL::Models::Continuous::ParticleLenia::Rule<float> rule{&state, &params};
        
        for (int i = 0; i < substeps; ++i) {
            rule.step();
        }

        float current_e = state.global_energy;
        float d_e = 0.0f;
        
        {
            std::lock_guard<std::mutex> hist_lock(hist_mutex);
            if (!energy_hist.empty()) {
                d_e = (current_e - energy_hist.back()) / (static_cast<float>(substeps) * params.dt);
            }
            
            energy_hist.push_back(current_e);
            energy_deriv_hist.push_back(d_e);
            
            if (energy_hist.size() > 500) {
                energy_hist.pop_front();
                energy_deriv_hist.pop_front();
            }
        }
    }

    bool handleCameraInput(float dx, float dy, float zoom_factor) override {
        std::lock_guard<std::mutex> lock(camera_mutex);
        if (zoom_factor != 1.0f) {
            extent /= zoom_factor;
            if (extent < 1.0f) extent = 1.0f;
        }
        if (dx != 0.0f || dy != 0.0f) {
            center_x -= dx * (2.0f * extent);
            center_y -= dy * (2.0f * extent);
        }
        return true;
    }

    void pushRenderData(RenderBuffer& buffer) override {
        float local_extent;
        float local_cx;
        float local_cy;
        {
            std::lock_guard<std::mutex> cam_lock(camera_mutex);
            local_extent = extent;
            local_cx = center_x;
            local_cy = center_y;
        }

        std::lock_guard<std::mutex> lock(state_mutex);
        const auto& particles = state.system.getParticles();

        int local_grid_size = grid_size;
        
        std::vector<float> float_data(local_grid_size * local_grid_size, 0.0f);
        float pixel_size = (2.0f * local_extent) / local_grid_size;

        if (render_U || render_G || render_E) {
            // Render continuous field using O(N) Spatial Hashing
            #pragma omp parallel for
            for (int py = 0; py < local_grid_size; ++py) {
                float world_y = local_cy - local_extent + (py + 0.5f) * pixel_size;
                for (int px = 0; px < local_grid_size; ++px) {
                    float world_x = local_cx - local_extent + (px + 0.5f) * pixel_size;
                    
                    float u_val = 0.0f;
                    float r_val = 0.0f;
                    
                    OpenCAL::Continuous::Vector<float, 2> qpos{world_x, world_y};
                    auto neighbors = state.hash_grid.queryNeighbors(qpos);
                    
                    for (std::size_t j : neighbors) {
                        const auto& p = particles[j];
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

                    int idx = py * local_grid_size + px;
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

        buffer.write(float_data, local_grid_size, local_grid_size);

        // Cache particles for UI thread overlay drawing to avoid locking state_mutex
        {
            std::lock_guard<std::mutex> rlock(render_mutex);
            render_particles_cache.clear();
            render_particles_cache.reserve(particles.size());
            for (const auto& p : particles) {
                render_particles_cache.push_back({p.pos[0], p.pos[1]});
            }
            render_cx = center_x;
            render_cy = center_y;
            render_extent = extent;
        }
    }

    void drawOverlay(ImDrawList* draw_list, ImVec2 p_min, ImVec2 p_max) override {
        if (!render_particles) return;
        
        std::vector<std::pair<float, float>> particles_copy;
        float local_cx, local_cy, local_extent;
        {
            // Only lock the lightweight render_mutex, NOT the heavy state_mutex
            std::lock_guard<std::mutex> rlock(render_mutex);
            particles_copy = render_particles_cache;
            local_cx = render_cx;
            local_cy = render_cy;
            local_extent = render_extent;
        }
        
        float screen_w = p_max.x - p_min.x;
        float screen_h = p_max.y - p_min.y;
        
        float particle_radius_world = 0.14f;
        float radius_px = (particle_radius_world / (2.0f * local_extent)) * screen_w;
        
        // Clamp min size to ensure they don't disappear if zoomed out too far
        if (radius_px < 1.5f) radius_px = 1.5f;

        for (const auto& p : particles_copy) {
            float norm_x = (p.first - local_cx + local_extent) / (2.0f * local_extent);
            float norm_y = (p.second - local_cy + local_extent) / (2.0f * local_extent);
            
            float screen_x = p_min.x + norm_x * screen_w;
            float screen_y = p_min.y + norm_y * screen_h;
            
            // Only draw if within screen
            if (screen_x + radius_px >= p_min.x && screen_x - radius_px <= p_max.x &&
                screen_y + radius_px >= p_min.y && screen_y - radius_px <= p_max.y) {
                
                // 3D Spherical Effect (Shadow -> Body -> Specular Highlight)
                draw_list->AddCircleFilled(ImVec2(screen_x, screen_y + radius_px*0.2f), radius_px * 1.2f, IM_COL32(0, 0, 0, 100)); // Shadow
                draw_list->AddCircleFilled(ImVec2(screen_x, screen_y), radius_px, IM_COL32(30, 30, 35, 255)); // Dark body
                draw_list->AddCircleFilled(ImVec2(screen_x - radius_px*0.25f, screen_y - radius_px*0.25f), radius_px * 0.35f, IM_COL32(100, 100, 110, 255)); // Highlight
            }
        }
    }

    void onImGuiRender(SimulationController* ctrl) override {
        if (ImGui::CollapsingHeader("Functions (Kernel & Growth)", ImGuiTreeNodeFlags_DefaultOpen)) {
            const int NUM_POINTS = 100;
            std::vector<float> kernel_arr(NUM_POINTS);
            std::vector<float> growth_arr(NUM_POINTS);

            float r_max = params.mu_k + 3.0f * params.sigma_k;
            if (r_max < 2.0f) r_max = 2.0f;
            
            for (int i = 0; i < NUM_POINTS; ++i) {
                float r = (static_cast<float>(i) / (NUM_POINTS - 1)) * r_max;
                float diff = r - params.mu_k;
                kernel_arr[i] = params.w_k * std::exp(-(diff * diff) / (params.sigma_k * params.sigma_k));
            }

            float u_min = params.mu_g - 3.0f * params.sigma_g;
            float u_max = params.mu_g + 3.0f * params.sigma_g;
            if (u_min > 0.0f) u_min = 0.0f;
            if (u_max < 1.0f) u_max = 1.0f;

            for (int i = 0; i < NUM_POINTS; ++i) {
                float u = u_min + (static_cast<float>(i) / (NUM_POINTS - 1)) * (u_max - u_min);
                float diff = u - params.mu_g;
                growth_arr[i] = std::exp(-(diff * diff) / (params.sigma_g * params.sigma_g));
            }

            ImGui::Text("Kernel Function K(r) [r: 0 to %.2f]", r_max);
            ImGui::PlotLines("##Kernel", kernel_arr.data(), NUM_POINTS, 0, nullptr, 0.0f, FLT_MAX, ImVec2(0, 80));
            
            ImGui::Text("Growth Function G(U) [U: %.2f to %.2f]", u_min, u_max);
            ImGui::PlotLines("##Growth", growth_arr.data(), NUM_POINTS, 0, nullptr, 0.0f, 1.1f, ImVec2(0, 80));
        }

        if (ImGui::CollapsingHeader("Parameter Library (SQLite)", ImGuiTreeNodeFlags_DefaultOpen)) {
            static char profile_name[128] = "My Custom Profile";
            ImGui::InputText("Profile Name", profile_name, IM_ARRAYSIZE(profile_name));
            ImGui::SameLine();
            if (ImGui::Button("Save Current Parameters")) {
                ParameterDatabase::getInstance().saveParameter(
                    profile_name, "manual",
                    params.mu_k, params.sigma_k, params.mu_g, params.sigma_g,
                    params.c_rep, params.dt, 0.0f, 0.0f
                );
            }

            ImGui::Separator();
            ImGui::Text("Saved Parameters:");

            auto profiles = ParameterDatabase::getInstance().getAllParameters();
            
            if (ImGui::BeginTable("ParamsTable", 9, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, ImVec2(0, 300))) {
                ImGui::TableSetupColumn("ID", ImGuiTableColumnFlags_WidthFixed, 30.0f);
                ImGui::TableSetupColumn("Name");
                ImGui::TableSetupColumn("Source");
                ImGui::TableSetupColumn("mu_k");
                ImGui::TableSetupColumn("sigma_k");
                ImGui::TableSetupColumn("mu_g");
                ImGui::TableSetupColumn("sigma_g");
                ImGui::TableSetupColumn("Speed");
                ImGui::TableSetupColumn("Actions");
                ImGui::TableHeadersRow();

                for (const auto& p : profiles) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0); ImGui::Text("%d", p.id);
                    ImGui::TableSetColumnIndex(1); ImGui::Text("%s", p.profile_name.c_str());
                    ImGui::TableSetColumnIndex(2); ImGui::Text("%s", p.source.c_str());
                    ImGui::TableSetColumnIndex(3); ImGui::Text("%.3f", p.mu_k);
                    ImGui::TableSetColumnIndex(4); ImGui::Text("%.3f", p.sigma_k);
                    ImGui::TableSetColumnIndex(5); ImGui::Text("%.3f", p.mu_g);
                    ImGui::TableSetColumnIndex(6); ImGui::Text("%.3f", p.sigma_g);
                    ImGui::TableSetColumnIndex(7); ImGui::Text("%.3f", p.speed);
                    ImGui::TableSetColumnIndex(8); 
                    
                    std::string load_id = "Load##" + std::to_string(p.id);
                    if (ImGui::Button(load_id.c_str())) {
                        std::lock_guard<std::mutex> lock(state_mutex);
                        params.mu_k = p.mu_k;
                        params.sigma_k = p.sigma_k;
                        params.mu_g = p.mu_g;
                        params.sigma_g = p.sigma_g;
                        params.c_rep = p.c_rep;
                        params.dt = p.dt;
                        params.recalculateWeights();
                        resetModelInternal();
                    }
                    ImGui::SameLine();
                    std::string del_id = "Del##" + std::to_string(p.id);
                    if (ImGui::Button(del_id.c_str())) {
                        ParameterDatabase::getInstance().deleteParameter(p.id);
                    }
                }
                ImGui::EndTable();
            }
        }

        if (ImGui::CollapsingHeader("Energy Analysis", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Use Fixed Seed (Reproducible)", &use_fixed_seed);
            ImGui::SameLine();
            ImGui::Checkbox("Use Embryo Mode (Dense Cluster)", &use_embryo_mode);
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
                    float avg_energy = 0.0f;
                    int window = 100; // Check over a larger 100-frame window
                    for (size_t i = energy_deriv_hist.size() - window; i < energy_deriv_hist.size(); ++i) {
                        float d = std::abs(energy_deriv_hist[i]);
                        if (d > max_abs_deriv) {
                            max_abs_deriv = d;
                        }
                        avg_energy += std::abs(energy_hist[i]);
                    }
                    avg_energy /= static_cast<float>(window);
                    
                    // Relative derivative to avoid float precision issues for large energy
                    float rel_deriv = (avg_energy > 1e-3f) ? (max_abs_deriv / avg_energy) : max_abs_deriv;
                    
                    if (rel_deriv < 1e-4f) {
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
        
        if (ImGui::CollapsingHeader("Evolution Explorer (MAP-Elites)", ImGuiTreeNodeFlags_None)) {
            if (!evolution_running) {
                ImGui::TextDisabled("MAP-Elites automatically searches 5D parameter space.");
                ImGui::Text("X-Axis: Mobility (Speed) | Y-Axis: Morphology (Spread)");
                if (ImGui::Button("Start MAP-Elites Evolution")) startEvolution();
            } else {
                if (ImGui::Button("Stop Evolution")) stopEvolution();
                ImGui::SameLine();
                ImGui::Text("Evolving (Mutating Elites)...");
            }
            
            ImVec2 start_pos = ImGui::GetCursorScreenPos();
            float cell_size = 12.0f;
            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            
            std::lock_guard<std::mutex> lock(map_mutex);
            int current_x_steps = static_cast<int>(map_elites_grid.size());
            int current_y_steps = current_x_steps > 0 ? static_cast<int>(map_elites_grid[0].size()) : 0;
            
            for (int x = 0; x < current_x_steps; ++x) {
                for (int y = 0; y < current_y_steps; ++y) {
                    ImVec2 p_min = ImVec2(start_pos.x + x * cell_size, start_pos.y + y * cell_size);
                    ImVec2 p_max = ImVec2(p_min.x + cell_size - 1.0f, p_min.y + cell_size - 1.0f);
                    
                    int status = map_elites_grid[x][y].status;
                    if (status == 3) {
                        draw_list->AddRectFilled(p_min, p_max, IM_COL32(0, 255, 100, 255)); // Active Life
                    } else if (status == 2) {
                        draw_list->AddRectFilled(p_min, p_max, IM_COL32(0, 0, 0, 255)); // Dead Crystal
                    } else if (status == 1) {
                        draw_list->AddRectFilled(p_min, p_max, IM_COL32(255, 0, 0, 255)); // Exploded
                    } else {
                        draw_list->AddRectFilled(p_min, p_max, IM_COL32(192, 192, 192, 255)); // Unexplored
                    }
                    
                    if (status > 0) {
                        ImGui::SetCursorScreenPos(p_min);
                        ImGui::InvisibleButton((std::string("cell_") + std::to_string(x) + "_" + std::to_string(y)).c_str(), ImVec2(cell_size, cell_size));
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Speed: %.3f\nSpread: %.3f\nAngVel: %.3f\nOscill: %.3f\nStatus: %s", 
                                map_elites_grid[x][y].avg_velocity, 
                                map_elites_grid[x][y].spatial_spread,
                                map_elites_grid[x][y].params.c_rep, // Temp reuse for showing angular vel
                                map_elites_grid[x][y].params.dt,    // Temp reuse for showing oscillation
                                (status == 3 ? "Active Life" : (status == 2 ? "Crystal/Dead" : "Exploded")));
                        }
                        if (ImGui::IsItemClicked()) {
                            params = map_elites_grid[x][y].params;
                            resetModel();
                        }
                    }
                }
            }
            ImGui::SetCursorScreenPos(ImVec2(start_pos.x, start_pos.y + current_y_steps * cell_size + 10.0f));
            ImGui::Dummy(ImVec2(0.0f, 0.0f));
        }
    }

private:
    std::mutex state_mutex;
    OpenCAL::Models::Continuous::ParticleLenia::State<float> state;
    OpenCAL::Models::Continuous::ParticleLenia::Parameters<float> params;
    
    // Toggles
    bool render_particles;
    bool render_U;
    bool render_G;
    bool render_E;

    int num_particles;
    bool use_fixed_seed;
    bool use_embryo_mode;

    // Rendering params
    int grid_size;
    float extent;
    float center_x;
    float center_y;

    // Analysis
    std::deque<float> energy_hist;
    std::deque<float> energy_deriv_hist;
    std::mutex hist_mutex; // Protects access to energy_hist and energy_deriv_hist
    bool auto_stop = false;
    int frames_stable = 0;
    int substeps;

    // Decouple UI rendering from state_mutex
    std::mutex render_mutex;
    std::mutex camera_mutex;
    std::vector<std::pair<float, float>> render_particles_cache;
    float render_cx = 0.0f;
    float render_cy = 0.0f;
    float render_extent = 15.0f;

    // True MAP-Elites
    struct Elite {
        OpenCAL::Models::Continuous::ParticleLenia::Parameters<float> params;
        float avg_velocity;
        float spatial_spread;
        float angular_velocity;
        float oscillation;
        int status = 0; // 0: Unexplored, 1: Exploded, 2: Dead/Crystal, 3: Active Life
    };
    std::vector<std::vector<Elite>> map_elites_grid;
    std::mutex map_mutex;
    std::atomic<bool> evolution_running;
    std::thread evolution_thread;

    int feature_x_steps = 20; // Speed bins
    int feature_y_steps = 20; // Spread bins

    void startEvolution() {
        if (evolution_running) return;
        if (evolution_thread.joinable()) {
            evolution_thread.join();
        }
        {
            std::lock_guard<std::mutex> lock(map_mutex);
            map_elites_grid.assign(feature_x_steps, std::vector<Elite>(feature_y_steps));
            
            // Pre-load from database
            auto history = ParameterDatabase::getInstance().getAllParameters();
            for (const auto& p : history) {
                int bin_x = std::clamp(static_cast<int>((p.speed / 0.15f) * feature_x_steps), 0, feature_x_steps - 1);
                int bin_y = std::clamp(static_cast<int>((p.spread / 20.0f) * feature_y_steps), 0, feature_y_steps - 1);
                
                auto& cell = map_elites_grid[bin_x][bin_y];
                float current_fitness = p.speed + p.angular_vel + p.oscillation;
                float old_fitness = cell.avg_velocity + cell.angular_velocity + cell.oscillation;
                
                if (cell.status < 3 || current_fitness > old_fitness) {
                    cell.params.mu_k = p.mu_k;
                    cell.params.sigma_k = p.sigma_k;
                    cell.params.mu_g = p.mu_g;
                    cell.params.sigma_g = p.sigma_g;
                    cell.params.c_rep = p.c_rep;
                    cell.params.dt = p.dt;
                    cell.params.recalculateWeights();
                    
                    cell.avg_velocity = p.speed;
                    cell.spatial_spread = p.spread;
                    cell.angular_velocity = p.angular_vel;
                    cell.oscillation = p.oscillation;
                    cell.status = 3; // Active Life
                }
            }
        }
        evolution_running = true;
        evolution_thread = std::thread(&ParticleLeniaModel::runEvolution, this);
    }

    void stopEvolution() {
        evolution_running = false;
        if (evolution_thread.joinable()) {
            evolution_thread.join();
        }
    }

    void runEvolution() {
        std::mt19937 gen(std::random_device{}());
        std::uniform_real_distribution<float> rand_param(0.0f, 1.0f);
        std::normal_distribution<float> mutation(0.0f, 0.1f);
        
        int iteration = 0;

        while (evolution_running) {
            OpenCAL::Models::Continuous::ParticleLenia::Parameters<float> test_params = params; // Base params

            // 1. Selection & Mutation
            bool parent_found = false;
            {
                std::lock_guard<std::mutex> lock(map_mutex);
                std::vector<std::pair<int, int>> valid_cells;
                for (int x = 0; x < feature_x_steps; ++x) {
                    for (int y = 0; y < feature_y_steps; ++y) {
                        if (map_elites_grid[x][y].status == 3) valid_cells.push_back({x, y});
                    }
                }
                if (!valid_cells.empty()) {
                    std::uniform_int_distribution<int> cell_dis(0, static_cast<int>(valid_cells.size() - 1));
                    auto [px, py] = valid_cells[cell_dis(gen)];
                    test_params = map_elites_grid[px][py].params;
                    parent_found = true;
                }
            }

            if (parent_found || iteration > 50) {
                // Mutate
                test_params.mu_k = std::max(0.1f, test_params.mu_k + mutation(gen) * 2.0f);
                test_params.sigma_k = std::max(0.01f, test_params.sigma_k + mutation(gen));
                test_params.mu_g = std::max(0.01f, test_params.mu_g + mutation(gen) * 0.5f);
                test_params.sigma_g = std::max(0.01f, test_params.sigma_g + mutation(gen) * 0.2f);
                test_params.c_rep = std::max(0.0f, test_params.c_rep + mutation(gen));
            } else {
                // Random Init
                test_params.mu_k = 0.5f + rand_param(gen) * 5.0f;
                test_params.sigma_k = 0.1f + rand_param(gen) * 1.5f;
                test_params.mu_g = 0.1f + rand_param(gen) * 1.0f;
                test_params.sigma_g = 0.05f + rand_param(gen) * 0.3f;
                test_params.c_rep = 0.5f + rand_param(gen) * 2.0f;
            }
            test_params.recalculateWeights();

            // 2. Embryo Dropper Initialization
            OpenCAL::Models::Continuous::ParticleLenia::State<float> test_state;
            int test_num = 400;
            std::normal_distribution<float> embryo_dis(0.0f, 3.0f); // Tight cluster
            for (int i = 0; i < test_num; ++i) {
                OpenCAL::Continuous::Particle<float, 2> p;
                p.pos[0] = embryo_dis(gen);
                p.pos[1] = embryo_dis(gen);
                test_state.system.addParticle(p);
            }

            OpenCAL::Models::Continuous::ParticleLenia::Rule<float> test_rule{&test_state, &test_params};

            bool exploded = false;
            
            // 3. Warmup (up to 2000 steps)
            for (int s = 0; s < 2000 && !exploded && evolution_running; ++s) {
                test_rule.step();

                if (s % 50 == 0) {
                    const auto& parts = test_state.system.getParticles();
                    OpenCAL::Continuous::Vector<float, 2> com{0.0f, 0.0f};
                    for (const auto& p : parts) com += p.pos;
                    com = com * (1.0f / test_num);
                    float max_spread = 0.0f;
                    for (const auto& p : parts) {
                        float dist = (p.pos - com).length();
                        if (dist > max_spread) max_spread = dist;
                    }
                    if (max_spread > 40.0f) exploded = true;
                }
            }

            if (!evolution_running) return;

            int status = 0;
            float avg_vel = 0.0f;
            float spread = 0.0f;
            float angular_vel = 0.0f;
            float oscillation = 0.0f;

            if (exploded) {
                status = 1; // Exploded
            } else {
                // 4. Evaluation Phase (100 steps)
                const auto& particles = test_state.system.getParticles();
                
                OpenCAL::Continuous::Vector<float, 2> com_start{0.0f, 0.0f};
                for (const auto& p : particles) com_start += p.pos;
                com_start = com_start * (1.0f / test_num);

                std::vector<float> spread_history;
                std::vector<float> energy_history;

                float total_ang_displacement = 0.0f;
                std::vector<OpenCAL::Continuous::Vector<float, 2>> prev_pos(test_num);
                for(int i=0; i<test_num; ++i) prev_pos[i] = particles[i].pos;
                OpenCAL::Continuous::Vector<float, 2> prev_com = com_start;

                for (int s = 0; s < 100; ++s) {
                    test_rule.step();
                    energy_history.push_back(test_state.global_energy);
                    
                    OpenCAL::Continuous::Vector<float, 2> current_com{0.0f, 0.0f};
                    for (const auto& p : particles) current_com += p.pos;
                    current_com = current_com * (1.0f / test_num);

                    float current_spread = 0.0f;
                    for(int i=0; i<test_num; ++i) {
                        current_spread += (particles[i].pos - current_com).length();
                        
                        // Angular displacement approx: cross product
                        OpenCAL::Continuous::Vector<float, 2> v1 = prev_pos[i] - prev_com;
                        OpenCAL::Continuous::Vector<float, 2> v2 = particles[i].pos - current_com;
                        float cross = v1[0]*v2[1] - v1[1]*v2[0];
                        float dot = v1[0]*v2[0] + v1[1]*v2[1];
                        total_ang_displacement += std::atan2(cross, dot);

                        prev_pos[i] = particles[i].pos;
                    }
                    current_spread /= test_num;
                    spread_history.push_back(current_spread);
                    prev_com = current_com;
                }

                avg_vel = (prev_com - com_start).length() / (100.0f * test_params.dt);
                angular_vel = std::abs(total_ang_displacement / (test_num * 100.0f * test_params.dt));

                float mean_spread = 0.0f;
                for (float sp : spread_history) mean_spread += sp;
                mean_spread /= 100.0f;
                spread = mean_spread;

                float var_spread = 0.0f;
                for (float sp : spread_history) var_spread += (sp - mean_spread) * (sp - mean_spread);
                oscillation = std::sqrt(var_spread / 100.0f);

                bool is_crystal = false;
                float max_e = -1e9f, min_e = 1e9f;
                // Only look at the last 20 steps to see if it completely stopped moving
                for (int s = 80; s < 100; ++s) {
                    if (energy_history[s] > max_e) max_e = energy_history[s];
                    if (energy_history[s] < min_e) min_e = energy_history[s];
                }
                if (std::abs(max_e - min_e) < 1e-4f) {
                    is_crystal = true;
                }

                // Life Detectors:
                // Fast moving OR rapidly rotating OR highly oscillating
                if (!is_crystal && (avg_vel > 0.02f || angular_vel > 0.05f || oscillation > 0.02f) && spread < 30.0f && spread > 0.5f) {
                    status = 3; // Active Life
                } else {
                    status = 2; // Dead/Crystal
                }
            }

            // 5. Place in MAP-Elites Grid
            // Feature X: Speed (0.0 to 0.15+) mapped to 0-19
            // Feature Y: Spread (0.0 to 20.0) mapped to 0-19
            int bin_x = std::clamp(static_cast<int>((avg_vel / 0.15f) * feature_x_steps), 0, feature_x_steps - 1);
            int bin_y = std::clamp(static_cast<int>((spread / 20.0f) * feature_y_steps), 0, feature_y_steps - 1);

            bool saved = false;
            {
                std::lock_guard<std::mutex> lock(map_mutex);
                auto& cell = map_elites_grid[bin_x][bin_y];
                // Fitness heuristic
                float current_fitness = avg_vel + angular_vel + oscillation;
                float old_fitness = cell.avg_velocity + cell.angular_velocity + cell.oscillation;

                if (status > cell.status || (status == 3 && cell.status == 3 && current_fitness > old_fitness)) {
                    cell.params = test_params;
                    cell.avg_velocity = avg_vel;
                    cell.spatial_spread = spread;
                    cell.angular_velocity = angular_vel;
                    cell.oscillation = oscillation;
                    cell.status = status;
                    saved = (status == 3);
                }
            }

            if (saved) {
                std::string elite_name = "MAP_Elite_S" + std::to_string(bin_x) + "_D" + std::to_string(bin_y);
                ParameterDatabase::getInstance().saveParameter(
                    elite_name, "map_elites", 
                    test_params.mu_k, test_params.sigma_k, test_params.mu_g, test_params.sigma_g,
                    test_params.c_rep, test_params.dt, avg_vel, spread, angular_vel, oscillation
                );
            }

            iteration++;
        }
    }
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_PARTICLE_LENIA_MODEL_HPP
