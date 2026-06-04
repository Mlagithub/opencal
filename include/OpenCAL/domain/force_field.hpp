#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <vector>

namespace opencal::lbm::domain {

/**
 * @brief Optional per-node force field (SoA layout).
 *
 * Stores body-force vectors Fx, Fy, Fz for every node.  The entire
 * container is only allocated when needed (multiphase, IBM, moving
 * walls, or explicit body forces).  When active_ is false, no heap
 * memory is consumed.
 *
 * Lifecycle:
 *   - allocate(N)   — called once during SimulationBuilder::build()
 *   - clear()       — called at the start of every time step
 *   - set_force()   — Phase A (pre_collision_hook) writes forces
 *   - force()       — Phase B (collision collapse) reads forces
 */
class ForceField {
public:
    ForceField() = default;

    /// Allocate storage for N nodes.  Must be called at most once.
    void allocate(core::Index N) {
        fx_.resize(N, 0.0);
        fy_.resize(N, 0.0);
        fz_.resize(N, 0.0);
        active_ = true;
    }

    /// Whether the force field is allocated and in use.
    bool active() const { return active_; }

    /// Read the 3D force vector at node idx.
    core::Vector<core::real_t, 3> force(core::Index idx) const {
        return {fx_[idx], fy_[idx], fz_[idx]};
    }

    /// Write a 3D force vector at node idx.
    void set_force(core::Index idx, const core::Vector<core::real_t, 3>& F) {
        fx_[idx] = F[0];
        fy_[idx] = F[1];
        fz_[idx] = F[2];
    }

    /// Set the x-component of the force at node idx.
    void set_fx(core::Index idx, core::real_t val) { fx_[idx] = val; }
    /// Set the y-component of the force at node idx.
    void set_fy(core::Index idx, core::real_t val) { fy_[idx] = val; }
    /// Set the z-component of the force at node idx.
    void set_fz(core::Index idx, core::real_t val) { fz_[idx] = val; }

    /// Zero all force components.  Called at the start of every time step.
    void clear() {
        std::fill(fx_.begin(), fx_.end(), 0.0);
        std::fill(fy_.begin(), fy_.end(), 0.0);
        std::fill(fz_.begin(), fz_.end(), 0.0);
    }

    /// Number of nodes.
    core::Index num_nodes() const { return static_cast<core::Index>(fx_.size()); }

    /// Raw pointer access for SIMD / direct manipulation.
    core::real_t* fx_data() { return fx_.data(); }
    core::real_t* fy_data() { return fy_.data(); }
    core::real_t* fz_data() { return fz_.data(); }
    const core::real_t* fx_data() const { return fx_.data(); }
    const core::real_t* fy_data() const { return fy_.data(); }
    const core::real_t* fz_data() const { return fz_.data(); }

private:
    std::vector<core::real_t> fx_;
    std::vector<core::real_t> fy_;
    std::vector<core::real_t> fz_;
    bool active_ = false;
};

} // namespace opencal::lbm::domain
