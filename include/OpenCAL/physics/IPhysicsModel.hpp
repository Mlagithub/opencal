#pragma once
// ============================================================================
//  IPhysicsModel.hpp — physical model abstraction interface (cold-path only)
// ============================================================================
//
//  IPhysicsModel<Lattice> defines the contract for LBM physical models.
//  It is called once during initialization — NEVER in the time-stepping loop.
//
//  Contract (4 pure virtual + 4 optional virtual):
//    spec()              → metadata (name, description, supported dimensions)
//    configure(view)     → extract & validate physics parameters from YAML
//    derive_physics(grid)→ compute lattice parameters (τ, ω, body_force, …)
//    init_fields(...)    → initialise distribution fields before time loop
//
//    num_distributions() → total distribution count (default 1)
//    distribution_tag(i) → lattice tag of the i-th distribution
//    collision_type(i)   → ComponentFactory key for i-th collision operator
//    has_interaction_force() → true if Phase-A interaction force sweep needed
//
//  All implementations self-register via ComponentFactory::regist().

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/grid_spec.hpp>
#include <OpenCAL/pipeline/physics_spec.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <configweave/config.h>
#include <OpenCAL/core/assert_policy.hpp>
#include <string>
#include <vector>

namespace opencal {

// Forward declarations (full types in pipeline/simulation.hpp)
template <typename Lattice> struct SimulationAssembly;
template <typename Lattice> struct SimulationSpec;

namespace preprocessing {
    struct ZoneDescriptor;
    class DistanceField;
}

// ============================================================================
//  LatticeTag — compile-time lattice descriptor → runtime enum
// ============================================================================
//  Used by distribution_tag() so SimulationBuilder can allocate the correct
//  FieldStorage (Q components × 2 buffers) without knowing the lattice type
//  at compile time.

enum class LatticeTag {
    D2Q5,
    D2Q9,
    D3Q7,
    D3Q19,
    D3Q27
};

// Forward-declare lattice types for specialisation
namespace opencal::core::lattice {
    struct D2Q5; struct D2Q9; struct D3Q7; struct D3Q19; struct D3Q27;
}

/// Map a compile-time lattice type to its runtime tag.
template <typename Lattice>
inline constexpr LatticeTag lattice_tag_of = LatticeTag::D2Q9;  // fallback

template <> inline constexpr LatticeTag lattice_tag_of<core::lattice::D2Q5>  = LatticeTag::D2Q5;
template <> inline constexpr LatticeTag lattice_tag_of<core::lattice::D2Q9>  = LatticeTag::D2Q9;
template <> inline constexpr LatticeTag lattice_tag_of<core::lattice::D3Q7>  = LatticeTag::D3Q7;
template <> inline constexpr LatticeTag lattice_tag_of<core::lattice::D3Q19> = LatticeTag::D3Q19;
template <> inline constexpr LatticeTag lattice_tag_of<core::lattice::D3Q27> = LatticeTag::D3Q27;

// ============================================================================
//  IPhysicsModel — physical model abstraction (cold-path only)
// ============================================================================

// ============================================================================
//  BoussinesqForceParams — swept parameters for buoyancy force
// ============================================================================

struct BoussinesqForceParams {
    core::real_t g_beta = 0;
    core::real_t T_ref = 0;
    int gravity_dir = 1;
};

// ============================================================================
//  IPhysicsModel — physical model abstraction (cold-path only)
// ============================================================================

template <typename Lattice>
class IPhysicsModel {
public:
    virtual ~IPhysicsModel() = default;

    // ── Core contract (pure virtual) ──────────────────────────────────────

    /// Human-readable model name (e.g. "IsothermalFlow", "Pseudopotential").
    virtual std::string_view name() const = 0;

    /// One-line description for logging and diagnostics.
    virtual std::string_view description() const = 0;

    /// Spatial dimensions this model supports (e.g. {2, 3} or {2}).
    virtual std::vector<int> supported_dimensions() const { return {2, 3}; }

    /// Extract and validate physics parameters from the YAML Physics sub-tree.
    /// Called once; grid is not yet determined at this point.
    /// @throws ConfigValidationFailed if required parameters are missing or invalid.
    virtual void configure(cfg::View physics_view) = 0;

    /// Derive lattice-scale parameters from physical parameters and grid size.
    /// Called after compute_grid(), before component instantiation.
    virtual PhysicsSpec derive_physics(const GridSpec& grid) const = 0;

    /// Override the characteristic length (called when L0 is auto-detected from geometry).
    /// Default: no-op.  IsothermalFlowModel overrides to store the value.
    virtual void set_L0(double /*L0*/) {}

    /// Initialise all distribution fields before the time loop starts.
    /// Called after SimulationBuilder::build().
    virtual void init_fields(
        SimulationAssembly<Lattice>& sim,
        const SimulationSpec<Lattice>& spec,
        const std::vector<preprocessing::ZoneDescriptor>& zones,
        const preprocessing::DistanceField* sdf = nullptr) const = 0;

    // ── Distribution declaration (optional, default N=1) ──────────────────

    /// Number of distribution functions this model requires.
    /// 1 for isothermal, 2 for Boussinesq thermal, N for multi-component.
    virtual int num_distributions() const { return 1; }

    /// Lattice tag of the i-th distribution.
    /// distribution 0 always matches the Lattice template parameter.
    virtual LatticeTag distribution_tag(int i) const;

    /// ComponentFactory key for the i-th distribution's collision operator.
    /// "BGK" by default; thermal models override for distribution 1 (e.g. "ThermalBGK").
    virtual std::string collision_type(int i) const { return "BGK"; }

    // ── Interaction force (optional) ──────────────────────────────────────

    /// Whether this model requires a Phase-A interaction-force sweep.
    /// Shan-Chen multiphase models override to return true.
    virtual bool has_interaction_force() const { return false; }

    // ── Field declarations ──────────────────────────────────────────────

    /// Names of additional scalar fields this model needs (e.g. "temperature").
    /// compile() allocates one FieldStorage(1 component) per name before
    /// calling init_fields(), and stores them in sim.additional_fields.
    virtual std::vector<std::string> additional_scalar_fields() const { return {}; }

    /// Relaxation frequency for distribution i.
    /// Default: distribution 0 uses PhysicsSpec::omega; others use 1.0.
    virtual core::real_t relaxation_frequency(int i, const PhysicsSpec& ps) const {
        (void)i; return (i == 0) ? ps.omega() : core::real_t(1.0);
    }

    // ── Sweep declarations ──────────────────────────────────────────────

    /// Whether this model needs per-zone thermal wall BC (Phase C).
    virtual bool needs_thermal_boundary() const { return false; }

    /// Parameters for built-in Boussinesq buoyancy force (Phase A).
    /// Returns nullopt if not applicable.
    virtual std::optional<BoussinesqForceParams> boussinesq_force_params() const {
        return std::nullopt;
    }

    // ── Component assembly (called after init_fields) ───────────────────

    /// Create typed components (dynamics, sweeps) and register them with
    /// the scheduler.  Called by compile() after all storage is allocated
    /// and init_fields() has set initial values.  The model has compile-time
    /// knowledge of all lattice types — template instantiation happens here.
    /// Default: no-op (single-distribution models don't need extra wiring).
    virtual void assemble(SimulationAssembly<Lattice>& /*sim*/,
                          const SimulationSpec<Lattice>& /*spec*/) const {}
};

// ============================================================================
//  distribution_tag() default implementation
// ============================================================================

template <typename Lattice>
LatticeTag IPhysicsModel<Lattice>::distribution_tag(int i) const {
    ASSERT_INDEX_IN(static_cast<std::size_t>(i), 1);
    return lattice_tag_of<Lattice>;
}

} // namespace opencal
