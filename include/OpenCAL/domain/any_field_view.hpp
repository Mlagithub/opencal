#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::domain {

/**
 * @brief Type-erased, non-owning view of ANY field — for IO cold paths only.
 */
class AnyFieldView {
public:
    template <typename ViewT>
    AnyFieldView(const ViewT& view)
        : num_nodes_(view.num_nodes())
        , num_components_(ViewT::num_components())
        , data_fn_([](const void* p, int c) -> const core::real_t* {
            return static_cast<const ViewT*>(p)->component_data(c);
          })
        , name_fn_([](int c) -> const char* {
            return ViewT::component_name(c);
          })
        , ptr_(&view)
    {}

    core::Index num_nodes()     const { return num_nodes_; }
    int num_components()        const { return num_components_; }
    const core::real_t* data(int c)   const { return data_fn_(ptr_, c); }
    const char* name(int c)     const { return name_fn_(c); }

private:
    core::Index num_nodes_;
    int num_components_;
    const core::real_t* (*data_fn_)(const void*, int);
    const char* (*name_fn_)(int);
    const void* ptr_;
};

} // namespace opencal::domain
