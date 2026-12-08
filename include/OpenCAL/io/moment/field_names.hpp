#pragma once
// ============================================================================
//  field_names.hpp — shared component names for written fields
// ============================================================================
//
//  A reader pairs a column with a component by name, so the names are defined
//  once here and reused by every writer.  The Pi order matches
//  MomentLayout::pi_index: row-major upper triangle.

#include <string>
#include <vector>

namespace opencal::io::moment
{

    inline char axis_name(int d)
    {
        return d == 0 ? 'x' : (d == 1 ? 'y' : 'z');
    }

    /// pi_xx, pi_xy, ..., in the layout storage order.
    template <int D>
    std::vector<std::string> pi_component_names()
    {
        std::vector<std::string> names;
        for (int i = 0; i < D; ++i)
            for (int j = i; j < D; ++j)
                names.push_back(std::string("pi_") + axis_name(i) +
                                axis_name(j));
        return names;
    }

    inline std::vector<std::string> velocity_component_names(int dim)
    {
        std::vector<std::string> names;
        for (int d = 0; d < dim; ++d)
            names.push_back(std::string("u") + axis_name(d));
        return names;
    }

} // namespace opencal::io::moment
