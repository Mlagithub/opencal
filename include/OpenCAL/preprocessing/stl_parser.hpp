#pragma once

#include <OpenCAL/core/math/vector.hpp>
#include <string>
#include <vector>
#include <fstream>
#include <OpenCAL/core/assert_policy.hpp>
#include <cstdint>

namespace opencal::preprocessing {

struct Triangle {
    core::Vector<core::real_t, 3> normal;
    core::Vector<core::real_t, 3> v1;
    core::Vector<core::real_t, 3> v2;
    core::Vector<core::real_t, 3> v3;
};

struct STLGeometry {
    std::vector<Triangle> triangles;
    core::Vector<core::real_t, 3> min_bound;
    core::Vector<core::real_t, 3> max_bound;
};

class STLParser {
public:
    static STLGeometry parse_binary(const std::string& filename);
};

} // namespace opencal::preprocessing
