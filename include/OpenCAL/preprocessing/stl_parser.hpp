#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/math/vector.hpp>

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace opencal::preprocessing
{

    struct Triangle
    {
        core::Vector<core::real_t, 3> normal;
        core::Vector<core::real_t, 3> v1;
        core::Vector<core::real_t, 3> v2;
        core::Vector<core::real_t, 3> v3;
    };

    struct STLGeometry
    {
        std::vector<Triangle> triangles;
        core::Vector<core::real_t, 3> min_bound;
        core::Vector<core::real_t, 3> max_bound;
    };

    class STLParser
    {
      public:
        static STLGeometry parse_binary(const std::string &filename);
    };

    /**
     * @brief Shift a parsed solid by `offset`.
     *
     * Meshes are authored in their own coordinate frame; placing one in a domain
     * must move the vertices and the cached bounds together, or voxelization and
     * grid sizing would disagree about where the solid is.
     */
    inline void translate(STLGeometry &geometry, const core::Vector<core::real_t, 3> &offset)
    {
        for (auto &triangle : geometry.triangles)
        {
            triangle.v1 += offset;
            triangle.v2 += offset;
            triangle.v3 += offset;
        }
        geometry.min_bound += offset;
        geometry.max_bound += offset;
    }

} // namespace opencal::preprocessing
