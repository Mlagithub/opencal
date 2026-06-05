#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <vector>

namespace opencal::lbm::domain {

/**
 * @brief Memory container for macroscopic fields (density, velocity).
 * 
 * Uses Structure of Arrays (SoA) for better vectorization (SIMD) 
 * across the cell index.
 */
class MacroField {
public:
    explicit MacroField(core::Index num_nodes) : num_nodes_(num_nodes) {
        rho_.resize(num_nodes_, 1.0);
        ux_.resize(num_nodes_, 0.0);
        uy_.resize(num_nodes_, 0.0);
        uz_.resize(num_nodes_, 0.0);
    }

    core::Index num_nodes() const { return num_nodes_; }

    core::real_t& rho(core::Index idx) { return rho_[idx]; }
    const core::real_t& rho(core::Index idx) const { return rho_[idx]; }

    core::real_t& ux(core::Index idx) { return ux_[idx]; }
    const core::real_t& ux(core::Index idx) const { return ux_[idx]; }

    core::real_t& uy(core::Index idx) { return uy_[idx]; }
    const core::real_t& uy(core::Index idx) const { return uy_[idx]; }
    
    core::real_t& uz(core::Index idx) { return uz_[idx]; }
    const core::real_t& uz(core::Index idx) const { return uz_[idx]; }

    template <int D>
    core::Vector<core::real_t, D> velocity(core::Index idx) const {
        core::Vector<core::real_t, D> u;
        u[0] = ux_[idx];
        if constexpr (D >= 2) u[1] = uy_[idx];
        if constexpr (D >= 3) u[2] = uz_[idx];
        return u;
    }

    template <int D>
    void set_velocity(core::Index idx, const core::Vector<core::real_t, D>& u) {
        ux_[idx] = u[0];
        if constexpr (D >= 2) uy_[idx] = u[1];
        if constexpr (D >= 3) uz_[idx] = u[2];
    }

    // Direct access to raw pointers for SIMD/OpenMP operations
    core::real_t* rho_data() { return rho_.data(); }
    const core::real_t* rho_data() const { return rho_.data(); }
    core::real_t* ux_data() { return ux_.data(); }
    const core::real_t* ux_data() const { return ux_.data(); }
    core::real_t* uy_data() { return uy_.data(); }
    const core::real_t* uy_data() const { return uy_.data(); }
    core::real_t* uz_data() { return uz_.data(); }
    const core::real_t* uz_data() const { return uz_.data(); }

private:
    core::Index num_nodes_;
    std::vector<core::real_t> rho_;
    std::vector<core::real_t> ux_;
    std::vector<core::real_t> uy_;
    std::vector<core::real_t> uz_;
};

/**
 * @brief Memory container for particle distribution functions (f_i).
 * 
 * Employs a pure Structure of Arrays (SoA) layout. Memory layout is 
 * flattened as: f[ parity ][ q ][ idx ]. 
 * 
 * To avoid deep copies between time steps, a ping-pong buffer approach 
 * is used natively through a 'parity' integer (0 or 1).
 * 
 * @tparam Lattice Type providing Q (number of velocities)
 */
template <typename Lattice, size_t BlockSize = 0>  // 0 = pure SoA (default)
class PdfField {
public:
    static constexpr size_t block_size = BlockSize;
    explicit PdfField(core::Index num_nodes) 
        : num_nodes_(num_nodes) {
        // Allocate space for two time steps: parity 0 and parity 1
        // Size: 2 * Q * N
        f_.resize(2 * Lattice::Q * num_nodes_, 0.0);
    }

    core::Index num_nodes() const { return num_nodes_; }

    /**
     * @brief Access the probability density function.
     * 
     * @param idx Node index
     * @param q Velocity direction index
     * @param parity Time step parity (0 or 1)
     * @return core::real_t& Reference to f_i
     */
    inline core::real_t& f(core::Index idx, int q, int parity) {
        LBM_HOT_ASSERT(parity == 0 || parity == 1);
        LBM_HOT_ASSERT(q >= 0 && q < Lattice::Q);
        LBM_HOT_ASSERT(idx < num_nodes_);
        
        // Memory Layout: 
        // Parity blocks -> Q blocks -> Node arrays
        // Parity block offset: parity * (Q * N)
        // Q block offset: q * N
        return f_[parity * (Lattice::Q * num_nodes_) + q * num_nodes_ + idx];
    }

    inline const core::real_t& f(core::Index idx, int q, int parity) const {
        LBM_HOT_ASSERT(parity == 0 || parity == 1);
        LBM_HOT_ASSERT(q >= 0 && q < Lattice::Q);
        LBM_HOT_ASSERT(idx < num_nodes_);
        return f_[parity * (Lattice::Q * num_nodes_) + q * num_nodes_ + idx];
    }

    // Reset all distribution functions to a specific value
    void fill(core::real_t val) {
        std::fill(f_.begin(), f_.end(), val);
    }

private:
    core::Index num_nodes_;
    std::vector<core::real_t> f_;
};

} // namespace opencal::lbm::domain
