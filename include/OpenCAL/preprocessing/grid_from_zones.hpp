#pragma once
// ============================================================================
//  grid_from_zones.hpp — dimension-aware grid computation from YAML zones
// ============================================================================
//
//  Extracted from pipeline/simulation.hpp.  Computes a GridSpec (Nx, Ny, Nz,
//  domain_min, dx) from zone geometric primitives (Box, Cylinder, Sphere).
//  Plane zones are skipped (no volume, don't affect the AABB).

#include <OpenCAL/pipeline/grid_spec.hpp>
#include <configweave/config.h>
#include <OpenCAL/io/logger.hpp>
#include <cmath>

namespace opencal::preprocessing {

inline GridSpec compute_grid(cfg::View zones_view, float dx_val) {
    GridSpec g;
    g.dx = {dx_val, dx_val, dx_val};
    auto arr = zones_view.array_view();
    if (!arr) return g;

    float xmin = 1e30f, ymin = 1e30f, zmin = 1e30f;
    float xmax = -1e30f, ymax = -1e30f, zmax = -1e30f;
    bool found = false;

    auto v2f = [](cfg::View v, size_t j) -> float {
        auto n = v.at(j);
        if (!n) return 0.0f;
        if (auto d = n->get_number()) return static_cast<float>(*d);
        if (auto i = n->get_int64())  return static_cast<float>(*i);
        return 0.0f;
    };

    for (size_t i = 0; i < arr->size(); ++i) {
        auto zv = zones_view.at(i);
        if (!zv) continue;
        auto geom = zv->subobj("geometry");
        if (!geom) continue;
        auto type_node = geom->subobj("type");
        if (!type_node) continue;
        auto gt = type_node->get_string();
        if (!gt || *gt == "Plane") continue;

        if (*gt == "Box") {
            auto mn = geom->subobj("min"), mx = geom->subobj("max");
            if (!mn || !mx) continue;
            float x0 = v2f(*mn, 0), y0 = v2f(*mn, 1), z0 = v2f(*mn, 2);
            float x1 = v2f(*mx, 0), y1 = v2f(*mx, 1), z1 = v2f(*mx, 2);
            xmin = std::min(xmin, x0); ymin = std::min(ymin, y0); zmin = std::min(zmin, z0);
            xmax = std::max(xmax, x1); ymax = std::max(ymax, y1); zmax = std::max(zmax, z1);
            found = true;
        } else if (*gt == "Cylinder") {
            auto c = geom->subobj("center");
            float cx = c ? v2f(*c, 0) : 0, cy = c ? v2f(*c, 1) : 0, cz = c ? v2f(*c, 2) : 0;
            auto rv = geom->lookup("radius");
            float r = 0;
            if (rv) {
                if (auto d = rv->get_number()) r = static_cast<float>(*d);
                else if (auto i = rv->get_int64()) r = static_cast<float>(*i);
            }
            auto hv = geom->lookup("height");
            float h = 0;
            if (hv) {
                if (auto d = hv->get_number()) h = static_cast<float>(*d);
                else if (auto i = hv->get_int64()) h = static_cast<float>(*i);
            }
            float hh = h * 0.5f;
            xmin = std::min(xmin, cx - hh); ymin = std::min(ymin, cy - r); zmin = std::min(zmin, cz - r);
            xmax = std::max(xmax, cx + hh); ymax = std::max(ymax, cy + r); zmax = std::max(zmax, cz + r);
            found = true;
        } else if (*gt == "Sphere") {
            auto c = geom->subobj("center");
            float cx = c ? v2f(*c, 0) : 0, cy = c ? v2f(*c, 1) : 0, cz = c ? v2f(*c, 2) : 0;
            auto rv = geom->lookup("radius");
            float r = 0;
            if (rv) {
                if (auto d = rv->get_number()) r = static_cast<float>(*d);
                else if (auto i = rv->get_int64()) r = static_cast<float>(*i);
            }
            xmin = std::min(xmin, cx - r); ymin = std::min(ymin, cy - r); zmin = std::min(zmin, cz - r);
            xmax = std::max(xmax, cx + r); ymax = std::max(ymax, cy + r); zmax = std::max(zmax, cz + r);
            found = true;
        }
    }

    if (!found) {
        OPENCAL_DEBUG("compute_grid: no finite zones found in config");
        return g;
    }
    g.domain_min = {xmin, ymin, zmin};

    auto round_up = [dx_val](float lo, float hi) {
        return std::max<core::Index>(
            1, static_cast<core::Index>(
                std::llround(static_cast<double>(hi - lo) / dx_val) + 1));
    };
    if (std::abs(dx_val - 1.0f) < 1e-6f) {
        g.Nx = static_cast<core::Index>(xmax - xmin) + 1;
        g.Ny = static_cast<core::Index>(ymax - ymin) + 1;
        g.Nz = std::max<core::Index>(1, static_cast<core::Index>(zmax - zmin) + 1);
    } else {
        g.Nx = round_up(xmin, xmax);
        g.Ny = round_up(ymin, ymax);
        g.Nz = round_up(zmin, zmax);
    }
    return g;
}

} // namespace opencal::preprocessing
