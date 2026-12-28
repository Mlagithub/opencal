#include <OpenCAL/preprocessing/stl_parser.hpp>

#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>

namespace opencal::preprocessing
{

    STLGeometry STLParser::parse_binary(const std::string &filename)
    {
        std::ifstream file(filename, std::ios::binary);
        ASSERT_FILE_OPENED(file.is_open(), filename, "Could not open STL file");

        char header[80];
        file.read(header, 80);
        ASSERT_IO_OK(file.good(), filename, "Failed to read STL header");

        uint32_t num_triangles = 0;
        file.read(reinterpret_cast<char *>(&num_triangles), sizeof(uint32_t));
        ASSERT_IO_OK(file.good(), filename, "Failed to read number of triangles");

        // ASCII STL starts with "solid" and has no triangle count, so the header
        // reads as a huge number.  Comparing against the real file size rejects
        // that and truncated files before allocating for the declared count.
        const auto data_start = file.tellg();
        file.seekg(0, std::ios::end);
        const auto file_size = static_cast<std::uint64_t>(file.tellg());
        file.seekg(data_start);
        const std::uint64_t expected_size =
            84ull + 50ull * static_cast<std::uint64_t>(num_triangles);
        ASSERT_ENSURE(file_size >= expected_size, InvalidArgument, filename,
                      "binary STL declares " + std::to_string(num_triangles) + " triangles (" +
                          std::to_string(expected_size) + " bytes) but the file holds " +
                          std::to_string(file_size) + " bytes; it is truncated or ASCII");

        STLGeometry geom;
        geom.triangles.reserve(num_triangles);

        bool first = true;

        // Binary STL stores every coordinate as a 32-bit float regardless of the
        // solver's working precision.  Read the raw floats and widen on the way in
        // so double-precision builds still consume standard files.
        auto read_vec3 = [&file](core::Vector<core::real_t, 3> &v)
        {
            float raw[3];
            file.read(reinterpret_cast<char *>(raw), sizeof(raw));
            for (int d = 0; d < 3; ++d)
                v[d] = static_cast<core::real_t>(raw[d]);
        };

        for (uint32_t i = 0; i < num_triangles; ++i)
        {
            Triangle t;
            read_vec3(t.normal);
            read_vec3(t.v1);
            read_vec3(t.v2);
            read_vec3(t.v3);

            uint16_t attr_count = 0;
            file.read(reinterpret_cast<char *>(&attr_count), sizeof(uint16_t));
            ASSERT_IO_OK(file.good(), filename, "Failed to read triangle data");

            geom.triangles.push_back(t);

            if (first)
            {
                geom.min_bound = t.v1;
                geom.max_bound = t.v1;
                first = false;
            }

            for (int d = 0; d < 3; ++d)
            {
                geom.min_bound[d] = std::min({geom.min_bound[d], t.v1[d], t.v2[d], t.v3[d]});
                geom.max_bound[d] = std::max({geom.max_bound[d], t.v1[d], t.v2[d], t.v3[d]});
            }
        }

        OPENCAL_INFO("STLParser: Successfully parsed ", num_triangles, " triangles from ",
                     filename);
        OPENCAL_INFO("STLParser: Bounding box min=[", geom.min_bound[0], ", ", geom.min_bound[1],
                     ", ", geom.min_bound[2], "], max=[", geom.max_bound[0], ", ",
                     geom.max_bound[1], ", ", geom.max_bound[2], "]");

        return geom;
    }

} // namespace opencal::preprocessing
