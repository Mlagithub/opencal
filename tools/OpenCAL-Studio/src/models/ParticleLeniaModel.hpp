#ifndef OPENCAL_STUDIO_PARTICLE_LENIA_MODEL_HPP
#define OPENCAL_STUDIO_PARTICLE_LENIA_MODEL_HPP

#include "../IStudioModel.hpp"
#include <vector>
#include <cmath>
#include <random>
#include <iostream>

namespace OpenCAL_Studio {

struct Particle {
    float x;
    float y;
};

class ParticleLeniaModel : public IStudioModel {
public:
    ParticleLeniaModel() 
        : mu_k(4.0f), sigma_k(1.0f), w_k(0.022f),
          mu_g(0.6f), sigma_g(0.15f), c_rep(1.0f),
          dt(0.1f), render_particles(true), render_U(false), render_G(true),
          num_particles(200), grid_size(200), extent(15.0f) {
        recalculateWeights();
    }

    void recalculateWeights() {
        // Calculate w_k such that the integral of K over the 2D space equals 1
        // Integral = 2 * pi * int_0^\infty r * exp(-((r-mu_k)/sigma_k)^2) dr
        // We approximate it numerically just like the colab notebook
        float dr = 0.01f;
        float sum = 0.0f;
        float min_r = std::max(0.0f, mu_k - 4.0f * sigma_k);
        float max_r = mu_k + 4.0f * sigma_k;
        for (float r = min_r; r <= max_r; r += dr) {
            float diff = r - mu_k;
            float y = std::exp(-(diff * diff) / (sigma_k * sigma_k)) * r;
            sum += y * dr;
        }
        w_k = 1.0f / (sum * 2.0f * 3.14159265359f);
    }

    std::string getModelName() const override {
        return "Particle Lenia";
    }

    std::string getModelDescription() const override {
        return "Continuous, particle-based artificial life-form moving via energy gradients.";
    }

    std::vector<Parameter> getParameters() override {
        std::vector<Parameter> params;
        params.push_back(Parameter::createFloat("Kernel Mu", &mu_k, 0.0f, 10.0f));
        params.push_back(Parameter::createFloat("Kernel Sigma", &sigma_k, 0.1f, 5.0f));
        params.push_back(Parameter::createFloat("Growth Mu", &mu_g, 0.0f, 2.0f));
        params.push_back(Parameter::createFloat("Growth Sigma", &sigma_g, 0.01f, 1.0f));
        params.push_back(Parameter::createFloat("Repulsion (c_rep)", &c_rep, 0.0f, 5.0f));
        params.push_back(Parameter::createFloat("Time Step (dt)", &dt, 0.01f, 1.0f));
        params.push_back(Parameter::createBool("Render Particles", &render_particles));
        params.push_back(Parameter::createBool("Render U Field", &render_U));
        params.push_back(Parameter::createBool("Render Growth Field", &render_G));
        params.push_back(Parameter::createInt("Particle Count", &num_particles, 10, 1000));
        return params;
    }

    void init() override {
        resetModel();
    }

    void resetModel() override {
        particles.resize(num_particles);
        std::mt19937 gen(42); // Fixed seed for reproducibility
        
        // Colab uses 12.0f extent for 200 particles: points0 = (jax.random.uniform(key, [200, 2])-0.5)*12.0
        // We will initialize them randomly inside a square [-6, 6] x [-6, 6]
        std::uniform_real_distribution<float> pos_dis(-6.0f, 6.0f);
        
        for (int i = 0; i < num_particles; ++i) {
            particles[i].x = pos_dis(gen);
            particles[i].y = pos_dis(gen);
        }
    }

    void step() override {
        recalculateWeights(); // Update w_k if mu_k or sigma_k changed via UI
        int n = static_cast<int>(particles.size());
        
        // Pass 1: Compute U_i and G'(U_i) for all particles
        std::vector<float> U(n, 0.0f);
        std::vector<float> G_prime(n, 0.0f);
        
        for (int i = 0; i < n; ++i) {
            float u_i = 0.0f;
            for (int j = 0; j < n; ++j) {
                float dx = particles[i].x - particles[j].x;
                float dy = particles[i].y - particles[j].y;
                float r = std::sqrt(dx*dx + dy*dy);
                
                float diff_k = r - mu_k;
                u_i += w_k * std::exp(-(diff_k * diff_k) / (sigma_k * sigma_k));
            }
            U[i] = u_i;
            
            float diff_g = u_i - mu_g;
            float g_u_i = std::exp(-(diff_g * diff_g) / (sigma_g * sigma_g));
            G_prime[i] = g_u_i * (-2.0f * diff_g / (sigma_g * sigma_g));
        }

        // Pass 2: Compute forces with non-symmetric local energy descent
        std::vector<float> F_x(n, 0.0f);
        std::vector<float> F_y(n, 0.0f);
        
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                float dx = particles[i].x - particles[j].x;
                float dy = particles[i].y - particles[j].y;
                float r = std::sqrt(dx * dx + dy * dy);

                if (r > 0.0001f) {
                    float diff_k = r - mu_k;
                    float exp_term_k = std::exp(-(diff_k * diff_k) / (sigma_k * sigma_k));
                    float k_prime = w_k * exp_term_k * (-2.0f * diff_k / (sigma_k * sigma_k));

                    float dir_x = dx / r;
                    float dir_y = dy / r;

                    float force_R = 0.0f;
                    if (r < 1.0f) {
                        force_R = c_rep * (1.0f - r);
                    }

                    float f_x_i = (G_prime[i] * k_prime + force_R) * dir_x;
                    float f_y_i = (G_prime[i] * k_prime + force_R) * dir_y;

                    float f_x_j = (G_prime[j] * k_prime + force_R) * (-dir_x);
                    float f_y_j = (G_prime[j] * k_prime + force_R) * (-dir_y);

                    F_x[i] += f_x_i;
                    F_y[i] += f_y_i;
                    F_x[j] += f_x_j;
                    F_y[j] += f_y_j;
                }
            }
        }

        for (int i = 0; i < n; ++i) {
            particles[i].x += dt * F_x[i];
            particles[i].y += dt * F_y[i];
        }
    }

    void pushRenderData(RenderBuffer& buffer) override {
        std::vector<float> float_data(grid_size * grid_size, 0.0f);
        float pixel_size = (2.0f * extent) / grid_size;

        if (render_U || render_G) {
            // Render continuous field (O(Pixels * N))
            #pragma omp parallel for
            for (int py = 0; py < grid_size; ++py) {
                float world_y = -extent + (py + 0.5f) * pixel_size;
                for (int px = 0; px < grid_size; ++px) {
                    float world_x = -extent + (px + 0.5f) * pixel_size;
                    
                    float u_val = 0.0f;
                    for (const auto& p : particles) {
                        float dx = world_x - p.x;
                        float dy = world_y - p.y;
                        float r = std::sqrt(dx*dx + dy*dy);
                        
                        float diff_k = r - mu_k;
                        u_val += w_k * std::exp(-(diff_k * diff_k) / (sigma_k * sigma_k));
                    }

                    int idx = py * grid_size + px;
                    float field_val = 0.0f;
                    if (render_U) field_val += u_val;
                    if (render_G) {
                        float diff_g = u_val - mu_g;
                        float g_val = std::exp(-(diff_g * diff_g) / (sigma_g * sigma_g));
                        field_val += g_val;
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
                int px_exact = static_cast<int>((p.x + extent) / pixel_size);
                int py_exact = static_cast<int>((p.y + extent) / pixel_size);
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

private:
    std::vector<Particle> particles;

    // Parameters
    float mu_k, sigma_k, w_k;
    float mu_g, sigma_g;
    float c_rep;
    float dt;
    
    // Toggles
    bool render_particles;
    bool render_U;
    bool render_G;

    int num_particles;

    // Rendering params
    int grid_size;
    float extent;
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_PARTICLE_LENIA_MODEL_HPP
