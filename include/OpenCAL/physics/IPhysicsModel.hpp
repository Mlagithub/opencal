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
//    init_fields(assembly, spec, zones, sdf)           → allocate + initialise
//    assemble(assembly, spec)                          → escape hatch (optional)
//    physics_config()                                  → cfg::View for pipeline
//
//  Models call sim.add_fluid_distribution() / add_scalar_distribution()
//  to allocate storage, then set tau, create dynamics, and initialise PDFs
//  directly on the returned Distribution references.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/grid_spec.hpp>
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

        virtual std::string_view name() const = 0;
        virtual std::string_view description() const = 0;
        virtual std::vector<int> supported_dimensions() const { return {2, 3}; }

        // ── Configuration ──────────────────────────────────────────────────

        /// Extract and validate physics parameters from the full YAML config.
        /// Models read Physics.* and Materials.* sections.
        virtual void configure(cfg::View full_config) = 0;

        /// Return the physics sub-view stored during configure().
        /// Used by the pipeline to call dynamics->configure(cfg) on default dynamics.
        virtual cfg::View physics_config() const { return cfg::View{nullptr}; }

        /// Primary lattice tag (used by MPI halo topology before distributions exist).
        virtual LatticeTag primary_lattice() const = 0;

        // ── Initialization & assembly ─────────────────────────────────────

        /// Allocate storage, create dynamics, initialise PDFs, bind channels,
        /// and create couplings.  All distributions are created by calling
        /// sim.add_fluid_distribution() / sim.add_scalar_distribution().
        virtual void init_fields(
            SimulationAssembly &sim,
            const SimulationSpec &spec,
            const std::vector<preprocessing::ZoneDescriptor> &zones,
            const preprocessing::DistanceField *sdf = nullptr) const = 0;

        /// Escape hatch: register custom sweeps not expressible via declarations.
        virtual void assemble(
            SimulationAssembly &sim,
            const SimulationSpec &spec) const {}
    };

} // namespace opencal
