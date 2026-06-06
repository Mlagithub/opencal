#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <cstdio>

namespace opencal::domain {

/**
 * @brief View for macroscopic fields (density, velocity).
 */
class MacroView {
public:
    explicit MacroView(FieldStorage& storage)
        : rho_(storage.component(0))
        , ux_(storage.component(1))
        , uy_(storage.component(2))
        , uz_(storage.component(3))
        , num_nodes_(storage.num_nodes())
    {}

    MacroView(core::real_t* rho, core::real_t* ux, core::real_t* uy, core::real_t* uz, core::Index num_nodes)
        : rho_(rho), ux_(ux), uy_(uy), uz_(uz), num_nodes_(num_nodes) {}

    core::Index num_nodes() const { return num_nodes_; }

    // Hot path
    inline core::real_t& rho(core::Index idx) { return rho_[idx]; }
    inline const core::real_t& rho(core::Index idx) const { return rho_[idx]; }

    inline core::real_t& ux(core::Index idx) { return ux_[idx]; }
    inline const core::real_t& ux(core::Index idx) const { return ux_[idx]; }

    inline core::real_t& uy(core::Index idx) { return uy_[idx]; }
    inline const core::real_t& uy(core::Index idx) const { return uy_[idx]; }
    
    inline core::real_t& uz(core::Index idx) { return uz_[idx]; }
    inline const core::real_t& uz(core::Index idx) const { return uz_[idx]; }

    template <int D>
    inline core::Vector<core::real_t, D> velocity(core::Index idx) const {
        core::Vector<core::real_t, D> u;
        u[0] = ux_[idx];
        if constexpr (D >= 2) u[1] = uy_[idx];
        if constexpr (D >= 3) u[2] = uz_[idx];
        return u;
    }

    template <int D>
    inline void set_velocity(core::Index idx, const core::Vector<core::real_t, D>& u) {
        ux_[idx] = u[0];
        if constexpr (D >= 2) uy_[idx] = u[1];
        if constexpr (D >= 3) uz_[idx] = u[2];
    }

    // Direct access to raw pointers for SIMD/OpenMP operations
    core::real_t* rho_data() { return rho_; }
    const core::real_t* rho_data() const { return rho_; }
    core::real_t* ux_data() { return ux_; }
    const core::real_t* ux_data() const { return ux_; }
    core::real_t* uy_data() { return uy_; }
    const core::real_t* uy_data() const { return uy_; }
    core::real_t* uz_data() { return uz_; }
    const core::real_t* uz_data() const { return uz_; }

    // Cold path
    static constexpr int num_components() { return 4; }
    const core::real_t* component_data(int c) const {
        switch (c) {
            case 0: return rho_;
            case 1: return ux_;
            case 2: return uy_;
            case 3: return uz_;
            default: return nullptr;
        }
    }
    static const char* component_name(int c) {
        switch (c) {
            case 0: return "rho";
            case 1: return "ux";
            case 2: return "uy";
            case 3: return "uz";
            default: return "unknown";
        }
    }

private:
    core::real_t* rho_;
    core::real_t* ux_;
    core::real_t* uy_;
    core::real_t* uz_;
    core::Index num_nodes_;
};

/**
 * @brief Non-owning view for particle distribution functions (f_i).
 * 
 * To avoid deep copies between time steps, a ping-pong buffer approach 
 * is used natively through a 'parity' integer (0 or 1).
 */
template <typename Lattice, size_t BlockSize = 0>
class PdfView {
public:
    static constexpr size_t block_size = BlockSize;

    explicit PdfView(FieldStorage& storage)
        : data_(storage.data()), num_nodes_(storage.num_nodes()) {}

    PdfView(core::real_t* data, core::Index num_nodes)
        : data_(data), num_nodes_(num_nodes) {}

    core::Index num_nodes() const { return num_nodes_; }

    // Hot path
    inline core::real_t& f(core::Index idx, int q, int parity) {
        LBM_HOT_ASSERT(parity == 0 || parity == 1);
        LBM_HOT_ASSERT(q >= 0 && q < Lattice::Q);
        LBM_HOT_ASSERT(idx < num_nodes_);
        return data_[parity * (Lattice::Q * num_nodes_) + q * num_nodes_ + idx];
    }

    inline const core::real_t& f(core::Index idx, int q, int parity) const {
        LBM_HOT_ASSERT(parity == 0 || parity == 1);
        LBM_HOT_ASSERT(q >= 0 && q < Lattice::Q);
        LBM_HOT_ASSERT(idx < num_nodes_);
        return data_[parity * (Lattice::Q * num_nodes_) + q * num_nodes_ + idx];
    }

    // Cold path
    static constexpr int num_components() { return 2 * Lattice::Q; }

    const core::real_t* component_data(int c) const {
        int parity = c / Lattice::Q;
        int q = c % Lattice::Q;
        return data_ + parity * (Lattice::Q * num_nodes_) + q * num_nodes_;
    }

    static const char* component_name(int c) {
        static thread_local char buf[32];
        int parity = c / Lattice::Q;
        int q = c % Lattice::Q;
        std::snprintf(buf, sizeof(buf), "f%d_p%d", q, parity);
        return buf;
    }

private:
    core::real_t* data_;
    core::Index num_nodes_;
};

} // namespace opencal::domain
