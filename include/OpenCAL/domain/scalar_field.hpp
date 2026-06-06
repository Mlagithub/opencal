#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>

namespace opencal::domain {

/**
 * @brief Single-component scalar view (temperature, concentration, etc.).
 *
 * Carries grid dimensions for consistency with other View types.
 */
class ScalarView {
public:
    explicit ScalarView(FieldStorage& storage,
                        core::Index nx = 0, core::Index ny = 0, core::Index nz = 1,
                        bool per_x = false, bool per_y = false, bool per_z = false)
        : data_(storage.data()), num_nodes_(storage.num_nodes())
        , nx_(nx), ny_(ny), nz_(nz)
        , per_x_(per_x), per_y_(per_y), per_z_(per_z)
    {}

    ScalarView(core::real_t* data, core::Index num_nodes,
               core::Index nx = 0, core::Index ny = 0, core::Index nz = 1,
               bool per_x = false, bool per_y = false, bool per_z = false)
        : data_(data), num_nodes_(num_nodes)
        , nx_(nx), ny_(ny), nz_(nz)
        , per_x_(per_x), per_y_(per_y), per_z_(per_z)
    {}

    core::Index num_nodes() const { return num_nodes_; }

    // ---- Topology queries ----
    core::Index nx() const { return nx_; }
    core::Index ny() const { return ny_; }
    core::Index nz() const { return nz_; }
    bool per_x() const { return per_x_; }
    bool per_y() const { return per_y_; }
    bool per_z() const { return per_z_; }
    bool is_3d() const { return nz_ > 1; }

    // Hot path
    core::real_t& operator()(core::Index idx) { return data_[idx]; }
    const core::real_t& operator()(core::Index idx) const { return data_[idx]; }

    core::real_t& value(core::Index idx) { return data_[idx]; }
    const core::real_t& value(core::Index idx) const { return data_[idx]; }

    core::real_t* data() { return data_; }
    const core::real_t* data() const { return data_; }

    // Cold path
    static constexpr int num_components() { return 1; }
    const core::real_t* component_data(int /*c*/) const { return data_; }
    static const char* component_name(int /*c*/) { return "value"; }

private:
    core::real_t* data_;
    core::Index num_nodes_;
    core::Index nx_, ny_, nz_;
    bool per_x_, per_y_, per_z_;
};

} // namespace opencal::domain
