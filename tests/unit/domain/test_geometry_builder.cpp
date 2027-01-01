#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/preprocessing/geometry_builder.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>
#include <OpenCAL/preprocessing/stl_parser.hpp>

#include <gtest/gtest.h>

#include "temp_dir.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace
{

    using opencal::core::Vector;
    using opencal::preprocessing::Triangle;

    using Vec3 = Vector<opencal::core::real_t, 3>;

    // Axis-aligned box offset to half-integer coordinates so no lattice node lies
    // exactly on a face; ray casting and the analytic box then agree unambiguously.
    const Vec3 BOX_MIN{opencal::core::real_t(2.5), opencal::core::real_t(2.5),
                       opencal::core::real_t(-1.0)};
    const Vec3 BOX_MAX{opencal::core::real_t(7.5), opencal::core::real_t(5.5),
                       opencal::core::real_t(1.0)};

    void write_vec3(std::ofstream &out, const Vec3 &v)
    {
        float raw[3] = {static_cast<float>(v[0]), static_cast<float>(v[1]),
                        static_cast<float>(v[2])};
        out.write(reinterpret_cast<const char *>(raw), sizeof(raw));
    }

    void write_triangle(std::ofstream &out, const Vec3 &a, const Vec3 &b, const Vec3 &c)
    {
        const Vec3 normal{0.0, 0.0, 0.0};
        write_vec3(out, normal);
        write_vec3(out, a);
        write_vec3(out, b);
        write_vec3(out, c);
        const std::uint16_t attribute = 0;
        out.write(reinterpret_cast<const char *>(&attribute), sizeof(attribute));
    }

    std::vector<Triangle> make_box_triangles()
    {
        const Vec3 p000{BOX_MIN[0], BOX_MIN[1], BOX_MIN[2]};
        const Vec3 p100{BOX_MAX[0], BOX_MIN[1], BOX_MIN[2]};
        const Vec3 p110{BOX_MAX[0], BOX_MAX[1], BOX_MIN[2]};
        const Vec3 p010{BOX_MIN[0], BOX_MAX[1], BOX_MIN[2]};
        const Vec3 p001{BOX_MIN[0], BOX_MIN[1], BOX_MAX[2]};
        const Vec3 p101{BOX_MAX[0], BOX_MIN[1], BOX_MAX[2]};
        const Vec3 p111{BOX_MAX[0], BOX_MAX[1], BOX_MAX[2]};
        const Vec3 p011{BOX_MIN[0], BOX_MAX[1], BOX_MAX[2]};

        std::vector<Triangle> out;
        auto add = [&out](const Vec3 &a, const Vec3 &b, const Vec3 &c)
        { out.push_back(Triangle{{0.0, 0.0, 0.0}, a, b, c}); };

        add(p000, p010, p110);
        add(p000, p110, p100); // z = min
        add(p001, p101, p111);
        add(p001, p111, p011); // z = max
        add(p000, p100, p101);
        add(p000, p101, p001); // y = min
        add(p010, p011, p111);
        add(p010, p111, p110); // y = max
        add(p000, p001, p011);
        add(p000, p011, p010); // x = min
        add(p100, p110, p111);
        add(p100, p111, p101); // x = max
        return out;
    }

    std::string write_box_stl()
    {
        const std::filesystem::path path = opencal::test_support::make_unique_path("test_box.stl");

        std::ofstream out(path, std::ios::binary);
        EXPECT_TRUE(out.is_open());
        if (!out.is_open())
            return {};

        const char header[80] = {};
        out.write(header, sizeof(header));

        const auto triangles = make_box_triangles();
        const std::uint32_t count = static_cast<std::uint32_t>(triangles.size());
        out.write(reinterpret_cast<const char *>(&count), sizeof(count));
        for (const auto &t : triangles)
            write_triangle(out, t.v1, t.v2, t.v3);

        out.close();
        return path.string();
    }

} // namespace

TEST(GeometryBuilder, ParsesBinaryStlWithFloatCoordinates)
{
    const std::string path = write_box_stl();
    EXPECT_FALSE(path.empty());

    const auto stl = opencal::preprocessing::STLParser::parse_binary(path);
    std::filesystem::remove(path);

    // Binary STL stores float32; a double build must widen rather than misread.
    EXPECT_EQ(stl.triangles.size(), static_cast<std::size_t>(12));
    EXPECT_NEAR(stl.min_bound[0], BOX_MIN[0], 1e-6);
    EXPECT_NEAR(stl.min_bound[1], BOX_MIN[1], 1e-6);
    EXPECT_NEAR(stl.min_bound[2], BOX_MIN[2], 1e-6);
    EXPECT_NEAR(stl.max_bound[0], BOX_MAX[0], 1e-6);
    EXPECT_NEAR(stl.max_bound[1], BOX_MAX[1], 1e-6);
    EXPECT_NEAR(stl.max_bound[2], BOX_MAX[2], 1e-6);
}

TEST(GeometryBuilder, MeshIndicatorClassifiesBoxInterior)
{
    const auto triangles = make_box_triangles();
    opencal::preprocessing::MeshIndicator indicator(triangles);

    EXPECT_TRUE(indicator.is_inside(
        Vec3{opencal::core::real_t(5.0), opencal::core::real_t(4.0), opencal::core::real_t(0.0)}));
    EXPECT_FALSE(indicator.is_inside(
        Vec3{opencal::core::real_t(0.0), opencal::core::real_t(0.0), opencal::core::real_t(0.0)}));
    EXPECT_FALSE(indicator.is_inside(
        Vec3{opencal::core::real_t(9.0), opencal::core::real_t(4.0), opencal::core::real_t(0.0)}));
}

TEST(GeometryBuilder, TranslationMovesMeshAndBounds)
{
    opencal::preprocessing::STLGeometry mesh;
    mesh.triangles = make_box_triangles();
    mesh.min_bound = Vec3{BOX_MIN[0], BOX_MIN[1], BOX_MIN[2]};
    mesh.max_bound = Vec3{BOX_MAX[0], BOX_MAX[1], BOX_MAX[2]};

    const Vec3 offset{opencal::core::real_t(3.3), opencal::core::real_t(-2.2),
                      opencal::core::real_t(4.7)};
    opencal::preprocessing::translate(mesh, offset);

    // Bounds must move with the vertices; grid sizing reads them, so a stale
    // box would size the domain at the mesh's original position.
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_NEAR(mesh.min_bound[d], BOX_MIN[d] + offset[d], 1e-9);
        EXPECT_NEAR(mesh.max_bound[d], BOX_MAX[d] + offset[d], 1e-9);
    }

    constexpr opencal::core::Index N = 12;
    const auto mesh_geom =
        opencal::preprocessing::build_geometry_from_mesh(mesh.triangles, N, N, N);

    const opencal::preprocessing::BoxIndicator box(
        Vec3{BOX_MIN[0] + offset[0], BOX_MIN[1] + offset[1], BOX_MIN[2] + offset[2]},
        Vec3{BOX_MAX[0] + offset[0], BOX_MAX[1] + offset[1], BOX_MAX[2] + offset[2]});
    const auto box_geom = opencal::preprocessing::build_geometry(box, N, N, N);

    for (opencal::core::Index n = 0; n < mesh_geom.flags.num_nodes(); ++n)
    {
        EXPECT_EQ(mesh_geom.flags.get_flag(n) != opencal::NodeFlag::FLUID,
                  box_geom.flags.get_flag(n) != opencal::NodeFlag::FLUID)
            << "node " << n;
    }
}

TEST(GeometryBuilder, StlMatchesAnalyticBoxGeometry)
{
    const std::string path = write_box_stl();
    EXPECT_FALSE(path.empty());

    constexpr opencal::core::Index NX = 10;
    constexpr opencal::core::Index NY = 8;

    const auto stl_geom = opencal::preprocessing::build_geometry_from_stl_file(path, NX, NY, 1);
    std::filesystem::remove(path);

    const opencal::preprocessing::BoxIndicator box(Vec3{BOX_MIN[0], BOX_MIN[1], BOX_MIN[2]},
                                                   Vec3{BOX_MAX[0], BOX_MAX[1], BOX_MAX[2]});
    const auto box_geom = opencal::preprocessing::build_geometry(box, NX, NY, 1);

    EXPECT_EQ(stl_geom.flags.num_nodes(), box_geom.flags.num_nodes());
    for (opencal::core::Index n = 0; n < stl_geom.flags.num_nodes(); ++n)
    {
        EXPECT_EQ(stl_geom.flags.get_flag(n) != opencal::NodeFlag::FLUID,
                  box_geom.flags.get_flag(n) != opencal::NodeFlag::FLUID)
            << "node " << n;
    }
    EXPECT_EQ(stl_geom.cut_links.size(), box_geom.cut_links.size());
}
