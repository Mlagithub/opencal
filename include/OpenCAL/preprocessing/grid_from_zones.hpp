#pragma once
// ============================================================================
//  grid_from_zones.hpp — dimension-aware grid computation from YAML zones
// ============================================================================
//
//  Extracted from pipeline/simulation.hpp.  Computes a GridSpec (Nx, Ny, Nz,
//  domain_min, dx) from zone geometric primitives (Box, Cylinder, Sphere).
//  Plane zones are skipped (no volume, don't affect the AABB).
//
//  Resolution-driven:  Dx = L0 / Resolution, then N = round(extent / Dx) + 1.

#include <OpenCAL/pipeline/grid_spec.hpp>
#include <configweave/config.h>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <cmath>
#include <optional>

namespace opencal::preprocessing {

/// Scan zones for the first Cylinder or Sphere and return 2 × radius as L0.
/// Returns nullopt if no such zone is found.
inline std::optional<double> detect_L0_from_zones(cfg::View zones_view) {
    auto arr = zones_view.array_view();
    if (!arr) return std::nullopt;

    for (size_t i = 0; i < arr->size(); ++i) {
        auto zv = zones_view.at(i);
        if (!zv) continue;
        auto geom = zv->subobj("geometry");
        if (!geom) continue;
        auto gt = core::get_opt<std::string>(geom.value(), "type");
        if (!gt) continue;

        if (*gt == "Cylinder" || *gt == "Sphere") {
            float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
            if (r > 0.0f) {
                auto L0 = 2.0 * static_cast<double>(r);
                OPENCAL_INFO("detect_L0_from_zones: L0 = 2 × radius = ", L0,
                             " from zone ", i, " (", *gt, ")");
                return L0;
            }
        }
    }
    OPENCAL_DEBUG("detect_L0_from_zones: no Cylinder/Sphere zone with radius > 0 found");
    return std::nullopt;
}

/// Compute GridSpec from Resolution and characteristic length L0.
/// Dx = L0 / resolution, then N = round((max - min) / Dx) + 1.
///
/// @param zones_view  YAML Zones array
/// @param resolution  Target cells across characteristic length (L_lb)
/// @param L0_phys     Characteristic physical length [m]
inline GridSpec compute_grid(cfg::View zones_view, int64_t resolution, double L0_phys) {
    GridSpec g;
    float dx_val = static_cast<float>(L0_phys / static_cast<double>(resolution));
    g.dx = {dx_val, dx_val, dx_val};

    OPENCAL_INFO("compute_grid: Resolution=", resolution, " L0=", L0_phys,
                 " → Dx=", dx_val);

    auto arr = zones_view.array_view();
    if (!arr) return g;

    core::Vector<float, 3> vmin{1e30f, 1e30f, 1e30f};
    core::Vector<float, 3> vmax{-1e30f, -1e30f, -1e30f};
    bool found = false;

    auto update_bounds = [&](const core::Vector<float, 3>& lo, const core::Vector<float, 3>& hi) {
        for (int j = 0; j < 3; ++j) {
            vmin[j] = std::min(vmin[j], lo[j]);
            vmax[j] = std::max(vmax[j], hi[j]);
        }
        found = true;
    };

    for (size_t i = 0; i < arr->size(); ++i) {
        auto zv = zones_view.at(i);
        if (!zv) continue;
        auto geom = zv->subobj("geometry");
        if (!geom) continue;
        auto gt = core::get_opt<std::string>(geom.value(), "type");
        if (!gt || *gt == "Plane") continue;

        if (*gt == "Box") {
            if (!geom->lookup("min") || !geom->lookup("max")) continue;
            update_bounds(core::get_vec_or<float, 3>(geom.value(), "min"),
                          core::get_vec_or<float, 3>(geom.value(), "max"));
        } else if (*gt == "Cylinder") {
            auto c = core::get_vec_or<float, 3>(geom.value(), "center");
            float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
            float h = core::get_val_or<float>(geom.value(), "height", 0.0f);
            std::string s_ax = core::get_val_or<std::string>(geom.value(), "axis", "z");
            float hh = h * 0.5f;
            core::Vector<float, 3> ext{r, r, r};
            if (s_ax == "x") ext[0] = hh;
            else if (s_ax == "y") ext[1] = hh;
            else ext[2] = hh;
            update_bounds({c[0] - ext[0], c[1] - ext[1], c[2] - ext[2]},
                          {c[0] + ext[0], c[1] + ext[1], c[2] + ext[2]});
        } else if (*gt == "Sphere") {
            auto c = core::get_vec_or<float, 3>(geom.value(), "center");
            float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
            update_bounds({c[0] - r, c[1] - r, c[2] - r},
                          {c[0] + r, c[1] + r, c[2] + r});
        }
    }

    if (!found) {
        OPENCAL_DEBUG("compute_grid: no finite zones found in config");
        return g;
    }
    g.domain_min = vmin;

    auto round_up = [dx_val](float lo, float hi) {
        return std::max<core::Index>(
            1, static_cast<core::Index>(
                std::llround(static_cast<double>(hi - lo) / dx_val) + 1));
    };
    g.Nx = round_up(vmin[0], vmax[0]);
    g.Ny = round_up(vmin[1], vmax[1]);
    g.Nz = round_up(vmin[2], vmax[2]);
    return g;
}

} // namespace opencal::preprocessing
