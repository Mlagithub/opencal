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

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/material_property.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace opencal
{

    struct Material
    {
        std::string name;

        // ── Bulk properties ──────────────────────────────────────────────
        std::optional<core::real_t> viscosity; // ν [lattice units]
        std::optional<core::real_t> density;   // ρ

        // ── Thermal properties ───────────────────────────────────────────
        std::optional<core::real_t> temperature;         // T (wall BC value)
        std::optional<core::real_t> thermal_diffusivity; // α

        // ── Body force ───────────────────────────────────────────────────
        std::optional<std::array<core::real_t, 3>> body_force; // [fx, fy, fz]

        // ── Phase-field properties ────────────────────────────────────────
        std::optional<core::real_t> phase_value;   // φ (order parameter)
        std::optional<core::real_t> contact_angle; // θ_eq [degrees]

        // ── Field-dependent property model ────────────────────────────────
        // Optional cold-path evaluator; when set it takes precedence over the
        // constant viscosity above, which remains available for constant materials.
        std::shared_ptr<const dynamics::IMaterialProperty> viscosity_property;

        // ── Future multiphase ────────────────────────────────────────────
        // std::optional<core::real_t> interaction_strength;  // G (Shan-Chen)
        // std::optional<core::real_t> surface_tension;        // σ
    };

    /// Ordered table of materials.  material_id is an index into this vector.
    /// Index 0 is reserved for the default fluid material.
    using MaterialTable = std::vector<Material>;

    /// Resolve the material table into the hot-path property table indexed by
    /// material id.  Constant entries keep the direct scalar path; evaluator
    /// entries are reduced once to their plain POD description.
    inline dynamics::MaterialPropertyTable build_material_property_table(
        const MaterialTable &materials)
    {
        dynamics::MaterialPropertyTable table;
        table.resize(materials.size());
        for (std::size_t material_id = 0; material_id < materials.size(); ++material_id)
        {
            const Material &material = materials[material_id];
            if (material.viscosity_property)
            {
                table.set_viscosity(material_id, material.viscosity_property->resolve());
                continue;
            }
            if (material.viscosity)
            {
                ASSERT_ENSURE(std::isfinite(static_cast<double>(*material.viscosity)) &&
                                  *material.viscosity > core::real_t(0),
                              ConfigValidationFailed, "Materials.viscosity",
                              "material '" + material.name +
                                  "' viscosity must be finite and positive");
                table.set_viscosity(
                    material_id,
                    dynamics::ResolvedMaterialProperty::constant_viscosity(*material.viscosity));
            }
        }
        table.finalize();
        return table;
    }

} // namespace opencal
