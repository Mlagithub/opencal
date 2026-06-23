#pragma once
// ============================================================================
//  material_spec.hpp — Material physical property bundle
// ============================================================================
//
//  Materials are named bundles of physical properties referenced by Zones.
//  Each cell in the domain carries a material_id (index into a material table)
//  that physics models query for local properties (viscosity, temperature, etc.).
//
//  Pattern inspired by OpenLB's material numbers and Palabos' per-cell dynamics.

#include <OpenCAL/core/types.hpp>
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace opencal {

struct Material {
    std::string name;

    // ── Bulk properties ──────────────────────────────────────────────
    std::optional<core::real_t> viscosity;            // ν [lattice units]
    std::optional<core::real_t> density;              // ρ

    // ── Thermal properties ───────────────────────────────────────────
    std::optional<core::real_t> temperature;          // T (wall BC value)
    std::optional<core::real_t> thermal_diffusivity;  // α

    // ── Body force ───────────────────────────────────────────────────
    std::optional<std::array<core::real_t, 3>> body_force;  // [fx, fy, fz]

    // ── Phase-field properties ────────────────────────────────────────
    std::optional<core::real_t> phase_value;          // φ (order parameter)
    std::optional<core::real_t> contact_angle;        // θ_eq [degrees]

    // ── Future multiphase ────────────────────────────────────────────
    // std::optional<core::real_t> interaction_strength;  // G (Shan-Chen)
    // std::optional<core::real_t> surface_tension;        // σ
};

/// Ordered table of materials.  material_id is an index into this vector.
/// Index 0 is reserved for the default fluid material.
using MaterialTable = std::vector<Material>;

} // namespace opencal
