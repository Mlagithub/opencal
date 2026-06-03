#pragma once

#include <OpenCAL/lbm/core/math/vector.hpp>
#include <string>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <cstdint>

namespace opencal::lbm::preprocessing {

struct Triangle {
    core::Vector<float, 3> normal;
    core::Vector<float, 3> v1;
    core::Vector<float, 3> v2;
    core::Vector<float, 3> v3;
};

struct STLGeometry {
    std::vector<Triangle> triangles;
    core::Vector<float, 3> min_bound;
    core::Vector<float, 3> max_bound;
};

class STLParser {
public:
    static STLGeometry parse_binary(const std::string& filename) {
        std::ifstream file(filename, std::ios::binary);
        if (!file) {
            throw std::runtime_error("Could not open STL file: " + filename);
        }

        char header[80];
        if (!file.read(header, 80)) {
            throw std::runtime_error("Failed to read STL header");
        }

        uint32_t num_triangles = 0;
        if (!file.read(reinterpret_cast<char*>(&num_triangles), sizeof(uint32_t))) {
            throw std::runtime_error("Failed to read number of triangles");
        }

        STLGeometry geom;
        geom.triangles.reserve(num_triangles);
        
        bool first = true;

        for (uint32_t i = 0; i < num_triangles; ++i) {
            Triangle t;
            file.read(reinterpret_cast<char*>(&t.normal[0]), 3 * sizeof(float));
            file.read(reinterpret_cast<char*>(&t.v1[0]), 3 * sizeof(float));
            file.read(reinterpret_cast<char*>(&t.v2[0]), 3 * sizeof(float));
            file.read(reinterpret_cast<char*>(&t.v3[0]), 3 * sizeof(float));
            
            uint16_t attr_count = 0;
            file.read(reinterpret_cast<char*>(&attr_count), sizeof(uint16_t));
            
            geom.triangles.push_back(t);
            
            if (first) {
                geom.min_bound = t.v1;
                geom.max_bound = t.v1;
                first = false;
            }
            
            for (int d = 0; d < 3; ++d) {
                geom.min_bound[d] = std::min({geom.min_bound[d], t.v1[d], t.v2[d], t.v3[d]});
                geom.max_bound[d] = std::max({geom.max_bound[d], t.v1[d], t.v2[d], t.v3[d]});
            }
        }

        return geom;
    }
};

} // namespace opencal::lbm::preprocessing
