#pragma once
// ============================================================================
//  IPhysicsModel.hpp — physical model abstraction interface (cold-path only)
// ============================================================================
//
//  IPhysicsModel defines the contract for LBM physical models.
//  It is called once during initialization — NEVER in the time-stepping loop.
//
//  Contract:
//    name() / description() / supported_dimensions()  → metadata
//    configure(view)                                   → YAML → parameters
//    derive_physics(grid)                              → lattice parameters (τ, …)
//    distribution_specs()                              → declare distributions
//    coupling_specs()                                  → declare interactions
//    init_fields(assembly, spec, zones, sdf)           → initialise fields
//    assemble(assembly, spec)                          → escape hatch (optional)
//
//  No template parameter — lattice diversity is expressed via DistributionSpec.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/grid_spec.hpp>
#include <OpenCAL/pipeline/physics_spec.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <configweave/config.h>

#include <string>
#include <string_view>
#include <vector>

namespace opencal
{

    // Forward declarations
    struct SimulationAssembly;
    struct SimulationSpec;

    namespace preprocessing
    {
        struct ZoneDescriptor;
        class DistanceField;
    }

    // ============================================================================
    //  IPhysicsModel — physical model abstraction (cold-path only)
    // ============================================================================

    class IPhysicsModel
    {
    public:
        virtual ~IPhysicsModel() = default;

        // ── Metadata ──────────────────────────────────────────────────────

        /// Human-readable model name (e.g. "IsothermalFlow", "Pseudopotential").
        virtual std::string_view name() const = 0;

        /// One-line description for logging and diagnostics.
        virtual std::string_view description() const = 0;

        /// Spatial dimensions this model supports (e.g. {2, 3} or {2}).
        virtual std::vector<int> supported_dimensions() const { return {2, 3}; }

        // ── Configuration ──────────────────────────────────────────────────

        /// Extract and validate physics parameters from the full YAML config.
        /// Models can read Physics.* and Materials.* sections.
        /// Called once; grid is not yet determined at this point.
        virtual void configure(cfg::View full_config) = 0;

        /// Derive lattice-scale parameters from physical parameters and grid size.
        virtual PhysicsSpec derive_physics(const GridSpec &grid) const = 0;

        /// Override the characteristic length (called when L0 is auto-detected).
        virtual void set_L0(double /*L0*/) {}

        // ── Declarations (replaces old num_distributions / distribution_tag /
        //     collision_type / additional_scalar_fields / has_interaction_force) ──

        /// Declare all distributions this model requires.
        virtual std::vector<DistributionSpec> distribution_specs() const = 0;

        /// Declare all inter-distribution couplings.
        /// Default: none (single-phase, single-component models).
        virtual std::vector<CouplingSpec> coupling_specs() const { return {}; }

        // ── Initialization & assembly ─────────────────────────────────────

        /// Initialise all distribution fields before the time loop starts.
        /// Concrete model implementations recover typed PdfViews via
        ///   d.pdf_view<Lattice>()   (std::any_cast + lattice_tag ASSERT).
        virtual void init_fields(
            SimulationAssembly &sim,
            const SimulationSpec &spec,
            const std::vector<preprocessing::ZoneDescriptor> &zones,
            const preprocessing::DistanceField *sdf = nullptr) const = 0;

        /// Escape hatch: register custom sweeps not expressible via declarations.
        /// Default: no-op.
        virtual void assemble(
            SimulationAssembly & /*sim*/,
            const SimulationSpec & /*spec*/) const {}
    };

} // namespace opencal
