#pragma once
// ============================================================================
//  probe_geometry.hpp — grid-aligned sampling locations for observers
// ============================================================================
//
//  Ghost-node conventions differ per zone type; resolving a line or plane from
//  configuration must therefore be identical for every observer that samples
//  one.  These helpers are the single place where `axis` and the transverse
//  indices turn into lattice node indices, and where an out-of-range request
//  becomes a startup error instead of an out-of-bounds read.

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace opencal::observers {

/// Segment along one axis.  Transverse coordinates not belonging to `axis`
/// are ignored; negative `start`/`end` mean "first/last node on the axis".
struct LineSpec {
    int axis = 1;
    core::Index x = 0;
    core::Index y = 0;
    core::Index z = 0;
    std::int64_t start = -1;
    std::int64_t end = -1;
};

/// Plane perpendicular to `axis`; `pos` is the index along that axis.
struct PlaneSpec {
    int axis = 2;
    std::int64_t pos = 0;
};

namespace detail {

inline std::array<core::Index, 3> grid_dims(const domain::MacroFieldView& macro)
{
    return {macro.nx(), macro.ny(), macro.nz()};
}

inline core::Index coord_to_index(const std::array<core::Index, 3>& c,
                                  const std::array<core::Index, 3>& dims)
{
    return c[0] + dims[0] * (c[1] + dims[1] * c[2]);
}

} // namespace detail

/// Node indices of `spec`, ordered along the axis.
inline std::vector<core::Index> build_line_nodes(const domain::MacroFieldView& macro,
                                                const LineSpec& spec)
{
    const auto dims = detail::grid_dims(macro);
    ASSERT_ENSURE(spec.axis >= 0 && spec.axis < 3, InvalidArgument, "LineProbe",
                  "axis must be 0, 1 or 2");
    const core::Index n = dims[static_cast<std::size_t>(spec.axis)];
    ASSERT_ENSURE(n > 0, InvalidArgument, "LineProbe", "line axis has no extent");
    const core::Index first =
        spec.start < 0 ? 0 : static_cast<core::Index>(spec.start);
    const core::Index last =
        spec.end < 0 ? n - 1 : static_cast<core::Index>(spec.end);

    ASSERT_ENSURE(first <= last && last < n, InvalidArgument, "LineProbe",
                  "line range [" + std::to_string(spec.start) + ", " +
                      std::to_string(spec.end) + ") exceeds axis extent " +
                      std::to_string(n));

    std::array<core::Index, 3> c{spec.x, spec.y, spec.z};
    for (int d = 0; d < 3; ++d) {
        if (d == spec.axis)
            continue;
        ASSERT_ENSURE(c[static_cast<std::size_t>(d)] < dims[static_cast<std::size_t>(d)],
                      InvalidArgument, "LineProbe",
                      "transverse index exceeds axis extent");
    }

    std::vector<core::Index> nodes;
    nodes.reserve(last - first + 1);
    for (core::Index i = first; i <= last; ++i) {
        c[static_cast<std::size_t>(spec.axis)] = i;
        nodes.push_back(detail::coord_to_index(c, dims));
    }
    return nodes;
}

/// Node indices of the plane, ordered z-major then y then x.
inline std::vector<core::Index> build_plane_nodes(const domain::MacroFieldView& macro,
                                                  const PlaneSpec& spec)
{
    const auto dims = detail::grid_dims(macro);
    ASSERT_ENSURE(spec.axis >= 0 && spec.axis < 3, InvalidArgument, "PlaneProbe",
                  "axis must be 0, 1 or 2");
    const core::Index n = dims[static_cast<std::size_t>(spec.axis)];
    ASSERT_ENSURE(n > 0, InvalidArgument, "PlaneProbe", "plane axis has no extent");
    ASSERT_ENSURE(spec.pos >= 0 && static_cast<core::Index>(spec.pos) < n,
                  InvalidArgument, "PlaneProbe",
                  "plane position exceeds axis extent " + std::to_string(n));

    std::array<core::Index, 3> c{0, 0, 0};
    c[static_cast<std::size_t>(spec.axis)] = static_cast<core::Index>(spec.pos);

    std::vector<core::Index> nodes;
    nodes.reserve(dims[0] * dims[1] * dims[2] / n);
    for (core::Index iz = 0; iz < dims[2]; ++iz) {
        if (spec.axis == 2 && iz != c[2])
            continue;
        for (core::Index iy = 0; iy < dims[1]; ++iy) {
            if (spec.axis == 1 && iy != c[1])
                continue;
            for (core::Index ix = 0; ix < dims[0]; ++ix) {
                if (spec.axis == 0 && ix != c[0])
                    continue;
                nodes.push_back(detail::coord_to_index({ix, iy, iz}, dims));
            }
        }
    }
    return nodes;
}

} // namespace opencal::observers
