#ifndef OPENCAL_MODELS_PARTICLE_LENIA_HPP
#define OPENCAL_MODELS_PARTICLE_LENIA_HPP

#include <OpenCAL/continuous/core/particle_system.hpp>
#include <OpenCAL/continuous/core/spatial_hash_grid.hpp>
#include <cmath>
#include <vector>
#include <algorithm>

namespace OpenCAL::Models::Continuous::ParticleLenia {

template <typename T = float>
struct Parameters {
    T mu_k = T(4.0);
    T sigma_k = T(1.0);
    T w_k = T(0.022);
    
    T mu_g = T(0.6);
    T sigma_g = T(0.15);
    T c_rep = T(1.0);
    
    T dt = T(0.1);
    
    void recalculateWeights() {
        T dr = T(0.01);
        T sum = T(0.0);
        T min_r = std::max(T(0.0), mu_k - T(4.0) * sigma_k);
        T max_r = mu_k + T(4.0) * sigma_k;
        for (T r = min_r; r <= max_r; r += dr) {
            T diff = r - mu_k;
            T y = std::exp(-(diff * diff) / (sigma_k * sigma_k)) * r;
            sum += y * dr;
        }
        w_k = T(1.0) / (sum * T(2.0) * T(3.14159265359));
    }
};

template <typename T = float>
struct State {
    ParticleSystem<T, 2> system;
    T global_energy = T(0.0);
};

template <typename T = float>
struct Rule {
    State<T>* state;
    Parameters<T>* params;

    // Optional structure for O(N) neighbor searches
    mutable SpatialHashGrid<T, 2> hash_grid{static_cast<T>(params->mu_k + 4.0 * params->sigma_k)};

    void step() const {
        auto& particles = state->system.getParticles();
        int n = static_cast<int>(particles.size());
        
        // Pass 0: Build Hash Grid
        // Ensure cell size is up-to-date with current parameters
        // The interaction radius is roughly mu_k + 4*sigma_k
        hash_grid = SpatialHashGrid<T, 2>(params->mu_k + T(4.0) * params->sigma_k);
        for (int i = 0; i < n; ++i) {
            hash_grid.insert(i, particles[i].pos);
        }

        // Pass 1: Compute U_i and G'(U_i)
        std::vector<T> U(n, T(0.0));
        std::vector<T> G_prime(n, T(0.0));
        T total_energy = T(0.0);
        
        for (int i = 0; i < n; ++i) {
            T u_i = T(0.0);
            auto neighbors = hash_grid.queryNeighbors(particles[i].pos);
            for (std::size_t j : neighbors) {
                T r = (particles[i].pos - particles[j].pos).length();
                T diff_k = r - params->mu_k;
                u_i += params->w_k * std::exp(-(diff_k * diff_k) / (params->sigma_k * params->sigma_k));
            }
            U[i] = u_i;
            total_energy += u_i;
            
            T diff_g = u_i - params->mu_g;
            T g_u_i = std::exp(-(diff_g * diff_g) / (params->sigma_g * params->sigma_g));
            G_prime[i] = g_u_i * (-T(2.0) * diff_g / (params->sigma_g * params->sigma_g));
        }
        state->global_energy = n > 0 ? (total_energy / static_cast<T>(n)) : T(0.0);

        // Pass 2: Compute forces
        for (int i = 0; i < n; ++i) {
            auto neighbors = hash_grid.queryNeighbors(particles[i].pos);
            for (std::size_t j : neighbors) {
                if (i < static_cast<int>(j)) { // Avoid double computation and self-interaction
                    Vector<T, 2> diff_vec = particles[i].pos - particles[j].pos;
                    T r = diff_vec.length();

                    if (r > T(0.0001)) {
                        T diff_k = r - params->mu_k;
                        T exp_term_k = std::exp(-(diff_k * diff_k) / (params->sigma_k * params->sigma_k));
                        T k_prime = params->w_k * exp_term_k * (-T(2.0) * diff_k / (params->sigma_k * params->sigma_k));

                        Vector<T, 2> dir = diff_vec / r;

                        T force_R = T(0.0);
                        if (r < T(1.0)) {
                            force_R = params->c_rep * (T(1.0) - r);
                        }

                        Vector<T, 2> f_i = dir * (G_prime[i] * k_prime + force_R);
                        Vector<T, 2> f_j = (dir * T(-1.0)) * (G_prime[j] * k_prime + force_R);
                        particles[i].force += f_i;
                        particles[j].force += f_j;
                    }
                }
            }
        }

        // Pass 3: Integrate (Particle Lenia uses first-order integration: pos += force * dt)
        state->system.integrateFirstOrder(params->dt);
    }
};

} // namespace OpenCAL::Models::Continuous::ParticleLenia

#endif // OPENCAL_MODELS_PARTICLE_LENIA_HPP
