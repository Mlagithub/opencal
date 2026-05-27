#ifndef OPENCAL_CPP_CORE_CONTINUOUS_PARTICLE_SYSTEM_HPP
#define OPENCAL_CPP_CORE_CONTINUOUS_PARTICLE_SYSTEM_HPP

#include "particle.hpp"
#include <vector>
#include <cstddef>

namespace OpenCAL::Continuous {

/**
 * @brief Manages a collection of continuous particles.
 * 
 * @tparam T The numeric type.
 * @tparam Dim The number of dimensions.
 * @tparam ExtraData Extra payload per particle.
 */
template <typename T, std::size_t Dim, typename ExtraData = void*>
class ParticleSystem {
public:
    using ParticleType = Particle<T, Dim, ExtraData>;

    ParticleSystem() = default;

    void addParticle(const ParticleType& p) {
        particles.push_back(p);
    }

    void clear() {
        particles.clear();
    }

    std::size_t size() const {
        return particles.size();
    }

    std::vector<ParticleType>& getParticles() {
        return particles;
    }

    const std::vector<ParticleType>& getParticles() const {
        return particles;
    }

    // Basic Euler Integration step
    void integrateEuler(T dt) {
        for (auto& p : particles) {
            if (p.mass > 0) {
                p.vel += p.force / p.mass * dt;
                p.pos += p.vel * dt;
            }
            // Reset forces after integration
            p.force = Vector<T, Dim>();
        }
    }
    
    // First-order position update directly from force (overdamped / Lenia style)
    void integrateFirstOrder(T dt) {
        for (auto& p : particles) {
            p.pos += p.force * dt;
            p.force = Vector<T, Dim>();
        }
    }

private:
    std::vector<ParticleType> particles;
};

} // namespace OpenCAL::Continuous

#endif // OPENCAL_CPP_CORE_CONTINUOUS_PARTICLE_SYSTEM_HPP
