#pragma once

#include <OpenCAL/core/types.hpp>
#include <vector>
#include <algorithm>

namespace opencal::domain {

/**
 * @brief One storage for all field types.
 *
 * Layout: component-major SoA — component c occupies
 *   data[c * num_nodes] .. data[(c+1) * num_nodes - 1]
 *
 * This is the ONLY owning class in the field system.
 */
class FieldStorage {
public:
    FieldStorage(core::Index num_nodes, core::Index num_components,
                 core::real_t init = 0.0)
        : data_(num_nodes * num_components, init)
        , num_nodes_(num_nodes)
        , num_components_(num_components)
    {}

    core::Index num_nodes()      const { return num_nodes_; }
    core::Index num_components() const { return num_components_; }

    /// Raw pointer to the flat buffer.
    core::real_t*       data()             { return data_.data(); }
    const core::real_t* data()       const { return data_.data(); }

    /// Pointer to the start of component c.
    core::real_t*       component(core::Index c)       { return data() + c * num_nodes_; }
    const core::real_t* component(core::Index c) const { return data() + c * num_nodes_; }

    void fill(core::real_t val) { std::fill(data_.begin(), data_.end(), val); }
    void fill(core::Index c, core::real_t val) {
        std::fill_n(component(c), num_nodes_, val);
    }

private:
    std::vector<core::real_t> data_;
    core::Index num_nodes_;
    core::Index num_components_;
};

} // namespace opencal::domain
