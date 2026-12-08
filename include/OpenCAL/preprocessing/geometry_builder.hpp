#pragma once
// ============================================================================
//  geometry_builder.hpp — indicator / mesh -> FlagField + cut links
// ============================================================================
//
//  Geometry preparation is method independent.  This builder produces the same
//  two artifacts every boundary model consumes:
//    - a FlagField classifying nodes (FLUID / SOLID_CURVED / ...);
//    - the flat list of cut links (core::SurfaceData) between SOLID_CURVED and
//      FLUID nodes.
//
//  Implicit indicators are classified directly.  Triangle meshes reuse the BVH
//  voxelizer, and the same BVH answers the inside queries made by link
//  detection.  Nothing here depends on a particular dynamics.

#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/preprocessing/bvh.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>
#include <OpenCAL/preprocessing/link_detector.hpp>
#include <OpenCAL/preprocessing/stl_parser.hpp>
#include <OpenCAL/preprocessing/voxelizer.hpp>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace opencal::preprocessing
{

    /// Generic geometry result: node classification plus cut links.
    struct GeometryData
    {
        domain::FlagField flags;
        std::vector<core::SurfaceData> cut_links;
    };

    namespace detail
    {

        /// BVH-backed inside test, so link detection stays O(log M) per query.
        class VoxelIndicator final : public IGeometryIndicator
        {
        public:
            explicit VoxelIndicator(const Voxelizer &voxelizer)
                : voxelizer_(voxelizer) {}

            bool is_inside(const core::Vector<core::real_t, 3> &p) const override
            {
                return voxelizer_.is_inside(p);
            }

        private:
            const Voxelizer &voxelizer_;
        };

    } // namespace detail

    /// Classify nodes from an implicit/CSG indicator and detect cut links.
    template <typename Lattice = core::lattice::D2Q9>
    GeometryData build_geometry(
        const IGeometryIndicator &indicator,
        core::Index nx, core::Index ny, core::Index nz,
        const core::Vector<core::real_t, 3> &domain_min = {0, 0, 0},
        const core::Vector<core::real_t, 3> &dx = {1, 1, 1},
        core::NodeFlag flag = core::NodeFlag::SOLID_CURVED)
    {
        domain::FlagField flags(nx * ny * nz);

        for (core::Index z = 0; z < nz; ++z)
        {
            for (core::Index y = 0; y < ny; ++y)
            {
                for (core::Index x = 0; x < nx; ++x)
                {
                    const core::Vector<core::real_t, 3> p{
                        domain_min[0] + static_cast<core::real_t>(x) * dx[0],
                        domain_min[1] + static_cast<core::real_t>(y) * dx[1],
                        domain_min[2] + static_cast<core::real_t>(z) * dx[2]};
                    if (indicator.is_inside(p))
                        flags.set_flag(z * (nx * ny) + y * nx + x, flag);
                }
            }
        }

        LinkDetector<Lattice> detector(flags, indicator, nx, ny, nz,
                                       domain_min, dx);
        auto cut_links = detector.detect();
        return GeometryData{std::move(flags), std::move(cut_links)};
    }

    /// Classify nodes from a closed triangle mesh and detect cut links.
    /// Voxelization and inside queries both use the BVH.
    template <typename Lattice = core::lattice::D2Q9>
    GeometryData build_geometry_from_mesh(
        const std::vector<Triangle> &triangles,
        core::Index nx, core::Index ny, core::Index nz,
        const core::Vector<core::real_t, 3> &domain_min = {0, 0, 0},
        const core::Vector<core::real_t, 3> &dx = {1, 1, 1},
        core::NodeFlag flag = core::NodeFlag::SOLID_CURVED)
    {
        BVH bvh(triangles);
        Voxelizer voxelizer(bvh);
        detail::VoxelIndicator indicator(voxelizer);

        domain::FlagField flags(nx * ny * nz);
        voxelizer.voxelize(flags, nx, ny, nz, domain_min, dx, flag);

        LinkDetector<Lattice> detector(flags, indicator, nx, ny, nz,
                                       domain_min, dx);
        auto cut_links = detector.detect();
        return GeometryData{std::move(flags), std::move(cut_links)};
    }

    /// Half-way staircase links for a binary solid mask.
    ///
    /// Every solid/fluid neighbour pair becomes one link whose direction points
    /// from the solid node to the fluid node and whose q is 1/2.  Pairs whose
    /// fluid node lies on a non-periodic face are skipped because that face is
    /// written by a prescribed boundary rather than by the wall correction.
    template <typename Lattice = core::lattice::D2Q9>
    std::vector<core::SurfaceData> build_staircase_links(
        core::span<const std::uint8_t> solid,
        core::Index nx, core::Index ny, core::Index nz,
        const std::array<bool, 3> &periodic = {false, false, false},
        std::int16_t zone_id = 0)
    {
        return LinkDetector<Lattice>::detect_half_way(
            solid, nx, ny, nz, periodic, zone_id);
    }

    /// Read a binary STL solid and produce the same artifacts as the mesh path.
    /// The caller chooses the grid; a 2D case passes nz = 1 with a thin
    /// extruded surface so every lattice site lies inside the slab.
    template <typename Lattice = core::lattice::D2Q9>
    GeometryData build_geometry_from_stl_file(
        const std::string &filename,
        core::Index nx, core::Index ny, core::Index nz,
        const core::Vector<core::real_t, 3> &domain_min = {0, 0, 0},
        const core::Vector<core::real_t, 3> &dx = {1, 1, 1},
        core::NodeFlag flag = core::NodeFlag::SOLID_CURVED)
    {
        const auto stl = STLParser::parse_binary(filename);
        return build_geometry_from_mesh<Lattice>(stl.triangles, nx, ny, nz,
                                                 domain_min, dx, flag);
    }

} // namespace opencal::preprocessing
