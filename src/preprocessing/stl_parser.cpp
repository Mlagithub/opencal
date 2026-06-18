#include <OpenCAL/preprocessing/stl_parser.hpp>
#include <fstream>
#include <algorithm>
#include <OpenCAL/io/logger.hpp>

namespace opencal::preprocessing {

STLGeometry STLParser::parse_binary(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    ASSERT_FILE_OPENED(file.is_open(), filename, "Could not open STL file");

    char header[80];
    file.read(header, 80);
    ASSERT_IO_OK(file.good(), filename, "Failed to read STL header");

    uint32_t num_triangles = 0;
    file.read(reinterpret_cast<char*>(&num_triangles), sizeof(uint32_t));
    ASSERT_IO_OK(file.good(), filename, "Failed to read number of triangles");

    STLGeometry geom;
    geom.triangles.reserve(num_triangles);
    
    bool first = true;

    for (uint32_t i = 0; i < num_triangles; ++i) {
        Triangle t;
        file.read(reinterpret_cast<char*>(&t.normal[0]), 3 * sizeof(core::real_t));
        file.read(reinterpret_cast<char*>(&t.v1[0]), 3 * sizeof(core::real_t));
        file.read(reinterpret_cast<char*>(&t.v2[0]), 3 * sizeof(core::real_t));
        file.read(reinterpret_cast<char*>(&t.v3[0]), 3 * sizeof(core::real_t));
        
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

    OPENCAL_INFO("STLParser: Successfully parsed ", num_triangles, " triangles from ", filename);
    OPENCAL_INFO("STLParser: Bounding box min=[", geom.min_bound[0], ", ", geom.min_bound[1], ", ", geom.min_bound[2], "], max=[",
                 geom.max_bound[0], ", ", geom.max_bound[1], ", ", geom.max_bound[2], "]");

    return geom;
}

} // namespace opencal::preprocessing
