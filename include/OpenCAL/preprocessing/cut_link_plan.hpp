#pragma once
// ============================================================================
//  cut_link_plan.hpp — shared cut-link construction from preprocessing output
// ============================================================================
//
//  Preprocessing owns the solid mask; a representation that needs cut links
//  (the moment engine today) consumes it through one helper instead of
//  rescanning flags and re-running the neighbour walk.

#include <OpenCAL/core/types.hpp>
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

    return LinkDetector<Lattice>::detect_half_way(
        core::span<const std::uint8_t>(prep.solid.data(), prep.solid.size()),
        nx, ny, nz, periodic);
}

} // namespace opencal::preprocessing
