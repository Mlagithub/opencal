#pragma once

#include <OpenCAL/core/types.hpp>
#include <vector>

namespace opencal::lbm::domain {

/**
 * @brief Single-component scalar field (temperature, concentration, etc.).
 *
 * Lightweight SoA container for a per-node scalar quantity.
 * Used by the thermal LBM for temperature T and by other
 * advection-diffusion solvers.
 */
class ScalarField {
public:
    explicit ScalarField(core::Index num_nodes, core::real_t init_val = 0.0)
        : num_nodes_(num_nodes)
    {
        data_.resize(num_nodes_, init_val);
    }

    core::Index num_nodes() const { return num_nodes_; }

    core::real_t& operator()(core::Index idx) { return data_[idx]; }
    const core::real_t& operator()(core::Index idx) const { return data_[idx]; }

    core::real_t& value(core::Index idx) { return data_[idx]; }
    const core::real_t& value(core::Index idx) const { return data_[idx]; }

    /// Zero all entries.
    void fill(core::real_t val) {
        std::fill(data_.begin(), data_.end(), val);
    }

    /// Raw pointer access for SIMD / bulk operations.
    core::real_t* data() { return data_.data(); }
    const core::real_t* data() const { return data_.data(); }

private:
    core::Index num_nodes_;
    std::vector<core::real_t> data_;
};

} // namespace opencal::lbm::domain
