#pragma once
// ============================================================================
//  probe_geometry.hpp — grid-aligned sampling locations for observers
// ============================================================================
//
//  Ghost-node conventions differ per zone type; resolving a line or plane from
//  configuration must therefore be identical for every observer that samples
//  one.  ProbeGeometry is the single place where an axis and transverse
//  indices turn into lattice node indices, and where an out-of-range request
//  becomes a startup error instead of an out-of-bounds read.

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace opencal::observers
{

    /// Segment along one axis.  Transverse coordinates not belonging to `axis`
    /// are ignored; negative `start`/`end` mean "first/last node on the axis".
    struct LineSpec
    {
        int axis = 1;
        core::Index x = 0;
        core::Index y = 0;
        core::Index z = 0;
        std::int64_t start = -1;
        std::int64_t end = -1;
    };

    /// Plane perpendicular to `axis`; `pos` is the index along that axis.
    struct PlaneSpec
    {
        int axis = 2;
        std::int64_t pos = 0;
    };

    /// 基于统一 GridGeometry 的探针坐标解析器；构造期固定网格几何，之后按线/面
    /// 规格解析出全局扁平节点序列。
    class ProbeGeometry
    {
      public:
        explicit ProbeGeometry(domain::GridGeometry grid) : grid_(std::move(grid))
        {
        }

        static ProbeGeometry from_macro(const domain::MacroFieldView &macro)
        {
            return ProbeGeometry(domain::GridGeometry(macro.nx(), macro.ny(), macro.nz()));
        }

        /// Node indices of `spec`, ordered along the axis.
        std::vector<core::Index> line_nodes(const LineSpec &spec) const
        {
            const core::LatticeIndex dims = grid_.box().hi;
            ASSERT_ENSURE(spec.axis >= 0 && spec.axis < 3, InvalidArgument, "LineProbe",
                          "axis must be 0, 1 or 2");
            const int axis = spec.axis;
            const core::Index extent =
                static_cast<core::Index>(axis == 0 ? dims.x : (axis == 1 ? dims.y : dims.z));
            ASSERT_ENSURE(extent > 0, InvalidArgument, "LineProbe", "line axis has no extent");
            const core::Index first = spec.start < 0 ? 0 : static_cast<core::Index>(spec.start);
            const core::Index last = spec.end < 0 ? extent - 1 : static_cast<core::Index>(spec.end);

            ASSERT_ENSURE(first <= last && last < extent, InvalidArgument, "LineProbe",
                          "line range [" + std::to_string(spec.start) + ", " +
                              std::to_string(spec.end) + ") exceeds axis extent " +
                              std::to_string(extent));

            std::array<core::Index, 3> coordinates{spec.x, spec.y, spec.z};
            const int extents[3]{dims.x, dims.y, dims.z};
            for (int candidate_axis = 0; candidate_axis < 3; ++candidate_axis)
            {
                if (candidate_axis == axis)
                    continue;
                ASSERT_ENSURE(coordinates[static_cast<std::size_t>(candidate_axis)] <
                                  static_cast<core::Index>(extents[candidate_axis]),
                              InvalidArgument, "LineProbe", "transverse index exceeds axis extent");
            }

            std::vector<core::Index> nodes;
            nodes.reserve(last - first + 1);
            for (core::Index i = first; i <= last; ++i)
            {
                coordinates[static_cast<std::size_t>(axis)] = i;
                nodes.push_back(grid_.flat_index(core::LatticeIndex{
                    static_cast<int>(coordinates[0]), static_cast<int>(coordinates[1]),
                    static_cast<int>(coordinates[2])}));
            }
            return nodes;
        }

        /// Node indices of the plane, ordered z-major then y then x.
        std::vector<core::Index> plane_nodes(const PlaneSpec &spec) const
        {
            const core::LatticeIndex dims = grid_.box().hi;
            ASSERT_ENSURE(spec.axis >= 0 && spec.axis < 3, InvalidArgument, "PlaneProbe",
                          "axis must be 0, 1 or 2");
            const int axis = spec.axis;
            const int extents[3]{dims.x, dims.y, dims.z};
            const core::Index extent = static_cast<core::Index>(extents[axis]);
            ASSERT_ENSURE(extent > 0, InvalidArgument, "PlaneProbe", "plane axis has no extent");
            ASSERT_ENSURE(spec.pos >= 0 && static_cast<core::Index>(spec.pos) < extent,
                          InvalidArgument, "PlaneProbe",
                          "plane position exceeds axis extent " + std::to_string(extent));

            std::array<core::Index, 3> coordinates{0, 0, 0};
            coordinates[static_cast<std::size_t>(axis)] = static_cast<core::Index>(spec.pos);

            std::vector<core::Index> nodes;
            nodes.reserve(static_cast<core::Index>(grid_.box().volume()) / extent);
            for (int iz = 0; iz < extents[2]; ++iz)
            {
                if (axis == 2 && static_cast<core::Index>(iz) != coordinates[2])
                    continue;
                for (int iy = 0; iy < extents[1]; ++iy)
                {
                    if (axis == 1 && static_cast<core::Index>(iy) != coordinates[1])
                        continue;
                    for (int ix = 0; ix < extents[0]; ++ix)
                    {
                        if (axis == 0 && static_cast<core::Index>(ix) != coordinates[0])
                            continue;
                        nodes.push_back(grid_.flat_index(core::LatticeIndex{ix, iy, iz}));
                    }
                }
            }
            return nodes;
        }

      private:
        domain::GridGeometry grid_;
    };

} // namespace opencal::observers
