#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>

namespace opencal::domain {

/**
 * @brief Single-component scalar view (temperature, concentration, etc.).
 *
 * Lightweight non-owning container for a per-node scalar quantity.
 * Used by the thermal LBM for temperature T and by other
 * advection-diffusion solvers.
 */
class ScalarView {
public:
    explicit ScalarView(FieldStorage& storage)
        : data_(storage.data()), num_nodes_(storage.num_nodes()) {}

    ScalarView(core::real_t* data, core::Index num_nodes)
        : data_(data), num_nodes_(num_nodes) {}

    core::Index num_nodes() const { return num_nodes_; }

    // Hot path
    core::real_t& operator()(core::Index idx) { return data_[idx]; }
    const core::real_t& operator()(core::Index idx) const { return data_[idx]; }

    core::real_t& value(core::Index idx) { return data_[idx]; }
    const core::real_t& value(core::Index idx) const { return data_[idx]; }

    /// Raw pointer access for SIMD / bulk operations.
    core::real_t* data() { return data_; }
    const core::real_t* data() const { return data_; }

    // Cold path
    static constexpr int num_components() { return 1; }
    const core::real_t* component_data(int /*c*/) const { return data_; }
    static const char* component_name(int /*c*/) { return "value"; }

private:
    core::real_t* data_;
    core::Index num_nodes_;
};

} // namespace opencal::domain
