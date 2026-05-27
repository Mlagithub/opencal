#ifndef OPENCAL_CPP_CORE_CONTINUOUS_PARTICLE_HPP
#define OPENCAL_CPP_CORE_CONTINUOUS_PARTICLE_HPP

#include "vector.hpp"

namespace OpenCAL::Continuous {

/**
 * @brief Represents a single particle in a continuous system.
 * 
 * @tparam T The numeric type (e.g. float, double).
 * @tparam Dim The number of dimensions.
 * @tparam ExtraData Any additional data struct you want the particle to carry.
 */
template <typename T, std::size_t Dim, typename ExtraData = void*>
struct Particle {
    Vector<T, Dim> pos;
    Vector<T, Dim> vel;
    Vector<T, Dim> force;
    
    T mass = 1.0;
    
    ExtraData data;

    Particle() = default;
    
    Particle(const Vector<T, Dim>& position) : pos(position), vel(), force() {}
};

} // namespace OpenCAL::Continuous

#endif // OPENCAL_CPP_CORE_CONTINUOUS_PARTICLE_HPP
