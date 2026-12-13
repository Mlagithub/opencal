#pragma once
// ============================================================================
//  cut_link_plan.hpp — shared cut-link construction from preprocessing output
// ============================================================================
//
//  Preprocessing owns the solid mask; a representation that needs cut links
//  (the moment engine today) consumes it through one helper instead of
//  rescanning flags and re-running the neighbour walk.
//
//  Two kinds of walls coexist in one plan:
//    * BounceBack / MovingWall nodes  → half-way links (q = 1/2, staircase)
//    * CurvedWall nodes               → sub-grid links (q from the fluid node,
//                                       resolved against the zone indicator)
//  The sub-grid links carry the real surface position, which is what makes the
//  O(dx) stair-step error of a curved obstacle disappear.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/preprocessing/link_detector.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace opencal::preprocessing
{

/// Cut links between wall nodes and their fluid neighbours.  Returns empty
/// when the domain has no solid nodes, so callers can skip the whole stage.
template <class Lattice>
std::vector<core::SurfaceData> build_cut_link_plan(
    const PreprocessingResult &prep,
    core::Index nx, core::Index ny, core::Index nz,
    const std::array<bool, 3> &periodic)
{
    const bool has_solid = std::any_of(
        prep.solid.begin(), prep.solid.end(),
        [](std::uint8_t s) { return s != 0; });
    if (!has_solid)
        return {};

    std::vector<core::SurfaceData> links =
        LinkDetector<Lattice>::detect_half_way(
            core::span<const std::uint8_t>(prep.solid.data(),
                                           prep.solid.size()),
            nx, ny, nz, periodic);

    // Curved zones are rebuilt below from their geometry; their staircase
    // links would otherwise be applied on top of the interpolated ones.
    const bool has_curved = std::any_of(
        prep.zones.begin(), prep.zones.end(), [](const ZoneDescriptor &zd) {
            return zd.flag_type == NodeFlag::SOLID_CURVED && zd.indicator;
        });
    if (!has_curved)
        return links;

    links.erase(
        std::remove_if(links.begin(), links.end(),
                       [&](const core::SurfaceData &link) {
                           return prep.flag_field.get_flag(link.wall_idx) ==
                                  NodeFlag::SOLID_CURVED;
                       }),
        links.end());

    for (const ZoneDescriptor &zd : prep.zones)
    {
        if (zd.flag_type != NodeFlag::SOLID_CURVED || !zd.indicator)
            continue;
        LinkDetector<Lattice> detector(prep.flag_field, *zd.indicator, nx, ny,
                                       nz, zd.domain_min, zd.dx);
        std::vector<core::SurfaceData> curved = detector.detect(periodic);
        for (core::SurfaceData &link : curved)
            link.zone_id = 0;
        links.insert(links.end(), curved.begin(), curved.end());
    }

    return links;
}

} // namespace opencal::preprocessing
