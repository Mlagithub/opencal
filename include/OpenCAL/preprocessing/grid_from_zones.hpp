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

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/io/logger.hpp>

#include <configweave/config.h>

#include <cmath>
#include <optional>

namespace opencal::preprocessing
{

    /// Scan zones for the first Cylinder or Sphere and return 2 × radius as L0.
    /// Returns nullopt if no such zone is found.
    std::optional<double> detect_L0_from_zones(cfg::View zones_view);

    /// Compute GridSpec from Resolution and characteristic length L0.
    /// Dx = L0 / resolution, then N = round((max - min) / Dx) + 1.
    ///
    /// @param zones_view  YAML Zones array
    /// @param resolution  Target cells across characteristic length (L_lb)
    /// @param L0_phys     Characteristic physical length [m]
    GridSpec compute_grid(cfg::View zones_view, int64_t resolution, double L0_phys);

} // namespace opencal::preprocessing
