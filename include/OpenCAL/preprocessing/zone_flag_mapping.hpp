#pragma once
// ============================================================================
//  zone_flag_mapping.hpp — boundary_kind string → NodeFlag enum mapping
// ============================================================================
//  Extracted from simulation.hpp add_zones_to_pipeline().  Single source of
//  truth for mapping YAML boundary_kind values to core::NodeFlag constants.

#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <string>

namespace opencal::preprocessing {

/// Map a YAML boundary_kind string to the corresponding NodeFlag.
/// Returns NodeFlag::FLUID for unknown keys.
inline core::NodeFlag map_boundary_kind_to_flag(const std::string& bk) {
    if (bk == "BounceBack")                return core::NodeFlag::SOLID_BOUNCE_BACK;
    if (bk == "CurvedWall")                return core::NodeFlag::SOLID_CURVED;
    if (bk == "MovingWall")                return core::NodeFlag::MOVING_WALL;
    if (bk == "VelocityInlet")             return core::NodeFlag::INLET_VELOCITY;
    if (bk == "PressureInlet")             return core::NodeFlag::INLET_PRESSURE;
    if (bk == "ZeroGradientOutlet" ||
        bk == "ConvectiveOutlet" ||
        bk == "ConvectiveOutflow")         return core::NodeFlag::OUTLET;
    if (bk == "Symmetry")                  return core::NodeFlag::SYMMETRY;
    if (bk == "Periodic")                  return core::NodeFlag::PERIODIC;
    return core::NodeFlag::FLUID;
}

} // namespace opencal::preprocessing
