#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/domain/field_storage.hpp>

namespace opencal::domain {

/**
 * @brief Optional per-node force view (SoA layout).
 *
 * Provides non-owning access to body-force vectors Fx, Fy, Fz for every node.
 */
class ForceView {
public:
    ForceView() : fx_(nullptr), fy_(nullptr), fz_(nullptr), num_nodes_(0) {}

    explicit ForceView(FieldStorage& storage)
        : fx_(storage.component(0))
        , fy_(storage.component(1))
        , fz_(storage.component(2))
        , num_nodes_(storage.num_nodes())
    {}

    ForceView(core::real_t* fx, core::real_t* fy, core::real_t* fz, core::Index num_nodes)
        : fx_(fx), fy_(fy), fz_(fz), num_nodes_(num_nodes) {}

    /// Number of nodes.
    core::Index num_nodes() const { return num_nodes_; }

    // Hot path

    /// Read the 3D force vector at node idx.
    inline core::Vector<core::real_t, 3> force(core::Index idx) const {
        return {fx_[idx], fy_[idx], fz_[idx]};
    }

    /// Write a 3D force vector at node idx.
    inline void set_force(core::Index idx, const core::Vector<core::real_t, 3>& F) {
        fx_[idx] = F[0];
        fy_[idx] = F[1];
        fz_[idx] = F[2];
    }

    /// Set the x-component of the force at node idx.
    inline void set_fx(core::Index idx, core::real_t val) { fx_[idx] = val; }
    /// Set the y-component of the force at node idx.
    inline void set_fy(core::Index idx, core::real_t val) { fy_[idx] = val; }
    /// Set the z-component of the force at node idx.
    inline void set_fz(core::Index idx, core::real_t val) { fz_[idx] = val; }

    /// Raw pointer access for SIMD / direct manipulation.
    core::real_t* fx_data() { return fx_; }
    core::real_t* fy_data() { return fy_; }
    core::real_t* fz_data() { return fz_; }
    const core::real_t* fx_data() const { return fx_; }
    const core::real_t* fy_data() const { return fy_; }
    const core::real_t* fz_data() const { return fz_; }

    // Cold path
    static constexpr int num_components() { return 3; }
    const core::real_t* component_data(int c) const {
        switch (c) {
            case 0: return fx_;
            case 1: return fy_;
            case 2: return fz_;
            default: return nullptr;
        }
    }
    static const char* component_name(int c) {
        switch (c) {
            case 0: return "fx";
            case 1: return "fy";
            case 2: return "fz";
            default: return "unknown";
        }
    }

private:
    core::real_t* fx_;
    core::real_t* fy_;
    core::real_t* fz_;
    core::Index num_nodes_;
};

} // namespace opencal::domain
