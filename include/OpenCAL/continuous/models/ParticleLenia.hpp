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
    SpatialHashGrid<T, 2> hash_grid{T(1.0)};

    struct InteractionCache {
        std::size_t neighbor_idx;
        T r;
        T exp_k;
    };
    mutable std::vector<std::vector<InteractionCache>> interaction_cache;
};

template <typename T = float>
struct Rule {
    State<T>* state;
    Parameters<T>* params;

    void step() const {
        auto& particles = state->system.getParticles();
        int n = static_cast<int>(particles.size());
        
        // Pass 0: Build Hash Grid
        // Ensure cell size is up-to-date with current parameters
        // The interaction radius is roughly mu_k + 4*sigma_k
        state->hash_grid = SpatialHashGrid<T, 2>(params->mu_k + T(4.0) * params->sigma_k);
        for (int i = 0; i < n; ++i) {
            state->hash_grid.insert(i, particles[i].pos);
        }

        state->interaction_cache.resize(n);

        // Pass 1: Compute U_i and G'(U_i)
        std::vector<T> U(n, T(0.0));
        std::vector<T> G_prime(n, T(0.0));
        T total_energy = T(0.0);
        
        #pragma omp parallel for reduction(+:total_energy)
        for (int i = 0; i < n; ++i) {
            T u_i = T(0.0);
            state->interaction_cache[i].clear();
            auto neighbors = state->hash_grid.queryNeighbors(particles[i].pos);
            for (std::size_t j : neighbors) {
                T r = (particles[i].pos - particles[j].pos).length();
                T diff_k = r - params->mu_k;
                T exp_k = std::exp(-(diff_k * diff_k) / (params->sigma_k * params->sigma_k));
                u_i += params->w_k * exp_k;

                state->interaction_cache[i].push_back({j, r, exp_k});
            }
            U[i] = u_i;
            total_energy += u_i;
            
            T diff_g = u_i - params->mu_g;
            T g_u_i = std::exp(-(diff_g * diff_g) / (params->sigma_g * params->sigma_g));
            G_prime[i] = g_u_i * (-T(2.0) * diff_g / (params->sigma_g * params->sigma_g));
        }
        state->global_energy = n > 0 ? (total_energy / static_cast<T>(n)) : T(0.0);

        // Pass 2: Compute forces
        #pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            for (const auto& cache : state->interaction_cache[i]) {
                if (i != static_cast<int>(cache.neighbor_idx)) { // Only avoid self-interaction
                    T r = cache.r;
                    if (r > T(0.0001)) {
                        T diff_k = r - params->mu_k;
                        T k_prime = params->w_k * cache.exp_k * (-T(2.0) * diff_k / (params->sigma_k * params->sigma_k));

                        Vector<T, 2> diff_vec = particles[i].pos - particles[cache.neighbor_idx].pos;
                        Vector<T, 2> dir = diff_vec / r;

                        T force_R = T(0.0);
                        if (r < T(1.0)) {
                            force_R = params->c_rep * (T(1.0) - r);
                        }

                        Vector<T, 2> f_i = dir * (G_prime[i] * k_prime + force_R);
                        particles[i].force += f_i;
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
