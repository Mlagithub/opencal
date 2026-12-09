#pragma once
// ============================================================================
//  scalar_boundary_builder.hpp — typed boundaries for auxiliary blocks
// ============================================================================
//
//  A model declares the scalar boundaries it needs as typed values
//  (`MaterialTemperatureWallSpec`, `PhaseFieldWettingSpec`).  This builder owns
//  construction: it resolves the block, collects the solid nodes once,
//  dispatches on the block's lattice, and installs the resulting sweep in the
//  scheme's post-collision stage.
//
//  The set of boundary kinds is closed, so `std::visit` over
//  `ScalarBoundarySpec` is exhaustive and type-checked; there is no string
//  kind and no untyped payload.

#include <OpenCAL/physics/model_definition.hpp>

#include <vector>

namespace opencal {
struct SimulationAssembly;
}

namespace opencal::pipeline {

class ScalarBoundaryBuilder
{
public:
    explicit ScalarBoundaryBuilder(SimulationAssembly& sim);

    /// Apply one declared boundary.  Missing blocks or an empty solid set make
    /// the boundary a no-op, matching the previous builder contract.
    void add(const ScalarBoundarySpec& spec);

    void add_all(const std::vector<ScalarBoundarySpec>& specs);

private:
    void add_material_temperature_wall(const MaterialTemperatureWallSpec& spec);
    void add_phasefield_wetting(const PhaseFieldWettingSpec& spec);

    /// Solid nodes shared by every scalar boundary; empty when none exist.
    std::vector<core::Index> solid_nodes() const;

    SimulationAssembly& sim_;
};

} // namespace opencal::pipeline
