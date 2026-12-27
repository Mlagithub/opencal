#pragma once
// ============================================================================
//  capability_table.hpp — single source of truth for rule capabilities
// ============================================================================
//
//  Every consumer that needs to know whether a collision rule is available
//  (registration, startup validation, diagnostics) reads this table.  Keeping
//  the attributes in one place is what prevents a registry entry and a
//  validator from drifting apart.
//
//  A rule row says which representations and lattices implement it.  SGS is a
//  separate wrapper placed on top of a base rule, so it has its own rows:
//  the Smagorinsky/Wale rows double as the compatibility aliases that select
//  the base rule plus that wrapper.

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/dynamics/physics_config.hpp>

#include <stdexcept>
#include <string>
#include <string_view>

namespace opencal::dynamics {

struct RuleInfo {
    const char* name;
    bool pdf;
    bool moment;
    bool d2q9;
    bool d3q19;
    bool d3q27;
    /// Whether the SGS wrappers can be layered on this rule.
    bool supports_sgs;
    bool supports_force;
    /// The moment-policy closed form of this rule is 3D-only even though the
    /// distribution path also has a 2D form.  A single lattice mask cannot
    /// express that asymmetry, so the narrower moment lattice set is recorded
    /// here instead of being repeated in the moment registry.
    bool moment_d2q9 = true;
};

inline constexpr RuleInfo kRuleTable[] = {
    // name            pdf   moment d2q9  d3q19 d3q27 sgs   force  moment_d2q9
    {"BGK",            true, true,  true, true, true, true, true},
    {"MRT",            true, false, true, true, true, true, true},
    {"TRT",            true, false, true, true, true, true, true},
    {"Regularized",    true, false, true, true, true, true, true},
    {"Cumulant",       true, true,  true, true, true, true, true, false},
    {"CentralMoment",  true, true,  true, true, true, true, true},
    {"Smagorinsky",    true, false, true, true, false, false, true},
    {"Wale",           true, false, true, true, false, false, true},
};

inline constexpr const RuleInfo* find_rule(std::string_view name)
{
    for (const auto& rule : kRuleTable)
        if (std::string_view(rule.name) == name)
            return &rule;
    return nullptr;
}

constexpr bool lattice_supported(const RuleInfo& rule, LatticeTag lattice)
{
    switch (lattice) {
    case LatticeTag::D2Q9: return rule.d2q9;
    case LatticeTag::D3Q19: return rule.d3q19;
    case LatticeTag::D3Q27: return rule.d3q27;
    default: return false;
    }
}

constexpr bool rule_supports(RepresentationKind representation,
                             LatticeTag lattice,
                             std::string_view dynamics)
{
    const RuleInfo* rule = find_rule(dynamics);
    if (rule == nullptr)
        return false;
    if (representation == RepresentationKind::Pdf) {
        if (!rule->pdf)
            return false;
    } else {
        if (!rule->moment)
            return false;
        if (lattice == LatticeTag::D2Q9 && !rule->moment_d2q9)
            return false;
    }
    return lattice_supported(*rule, lattice);
}

/// Reject a combination before any storage or hot loop exists.  Every message
/// names the configuration field so the user can point at the YAML key.
inline void validate_physics(RepresentationKind representation,
                             LatticeTag lattice,
                             const NormalizedPhysics& physics,
                             BackendKind backend,
                             bool has_body_force = false)
{
    const std::string& rule_name = physics.dynamics;
    const SgsVariant sgs_variant = physics.sgs;
    const std::string sgs_name =
        std::string(sgs_variant_name(sgs_variant));

    const RuleInfo* rule = find_rule(rule_name);
    if (rule == nullptr) {
        throw std::invalid_argument(
            "Physics.Dynamics: unknown value '" + rule_name +
            "'; valid values: " + kDynamicsValueList);
    }

    // Smagorinsky and Wale are both alias names for BGK plus their wrapper.
    // An explicit Physics.Sgs leaves the alias as the base rule, which has no
    // row of its own; explain how to split the two fields instead of letting
    // the generic SGS-on-rule error hide the alias.
    if ((rule_name == "Smagorinsky" || rule_name == "Wale") &&
        sgs_variant != SgsVariant::None) {
        throw std::invalid_argument(
            "Physics.Dynamics: '" + rule_name +
            "' is an SGS alias that already selects the " + rule_name +
            " wrapper and cannot be combined with Physics.Sgs='" + sgs_name +
            "'; either keep Physics.Sgs='" + sgs_name +
            "' and set Physics.Dynamics to a base rule (BGK, MRT, TRT, "
            "Regularized, Cumulant or CentralMoment), or set Physics.Sgs to "
            "None to use the alias");
    }

    if (!rule_supports(representation, lattice, rule_name)) {
        const std::string rep_name =
            representation == RepresentationKind::Moment ? "Moment" : "Pdf";
        if (representation == RepresentationKind::Moment && !rule->moment) {
            throw std::invalid_argument(
                "Physics.Dynamics: '" + rule_name +
                "' is not implemented for the Moment representation; "
                "supported values: BGK, CentralMoment, Cumulant");
        }
        if (representation == RepresentationKind::Pdf && !rule->pdf) {
            throw std::invalid_argument(
                "Physics.Dynamics: '" + rule_name +
                "' is not implemented for the Pdf representation; "
                "supported values: " + kDynamicsValueList);
        }
        if (representation == RepresentationKind::Moment &&
            lattice == LatticeTag::D2Q9 && !rule->moment_d2q9) {
            throw std::invalid_argument(
                "Physics.Lattice: '" + rule_name +
                "' has no Moment implementation on D2Q9; use D3Q19 or D3Q27 "
                "for the Moment representation");
        }
        throw std::invalid_argument(
            "Physics.Lattice: '" + rule_name + "' is not supported on " +
            std::string(lattice_name(lattice)) + " for the " + rep_name +
            " representation; valid lattices: D2Q9, D3Q19, D3Q27");
    }

    if (sgs_variant != SgsVariant::None) {
        if (!rule->supports_sgs) {
            throw std::invalid_argument(
                "Physics.Sgs: '" + sgs_name + "' cannot be layered on rule '" +
                rule_name + "'; use BGK, MRT, TRT, Regularized, Cumulant or "
                "CentralMoment as the base rule");
        }
        // The PDF wrappers only exist for D2Q9 and D3Q19.  The Moment
        // wrapper is lattice-agnostic because the base rule's Moment lattice
        // support was already checked above.
        if (representation == RepresentationKind::Pdf &&
            !rule_supports(RepresentationKind::Pdf, lattice, sgs_name)) {
            throw std::invalid_argument(
                "Physics.Sgs: '" + sgs_name + "' is not supported on " +
                std::string(lattice_name(lattice)) +
                "; the LES wrappers support D2Q9 and D3Q19 only");
        }
    }

    // A non-zero body force needs a rule that implements the force source.
    // Every rule currently does, but the check keeps a future force-free rule
    // from silently ignoring Physics.BodyForce.
    if (has_body_force && !rule->supports_force) {
        throw std::invalid_argument(
            "Physics.BodyForce: rule '" + rule_name +
            "' does not implement a body force; remove Physics.BodyForce or "
            "choose a force-capable Dynamics value");
    }

    switch (backend) {
    case BackendKind::CpuSerial:
    case BackendKind::CpuOmp:
    case BackendKind::Cuda:
        break;
    default:
        throw std::invalid_argument(
            "Execution.Backend: unknown value; valid values: CpuSerial, "
            "CpuOmp, Cuda");
    }

    if (representation == RepresentationKind::Pdf &&
        backend == BackendKind::Cuda && sgs_variant != SgsVariant::None) {
        throw std::invalid_argument(
            "Execution.Backend: the GPU path does not apply an LES wrapper to "
            "the Pdf representation; use CpuSerial or CpuOmp, or set "
            "Physics.Sgs to None");
    }

    if (representation == RepresentationKind::Moment &&
        backend == BackendKind::Cuda) {
        // Cumulant needs the full cumulant transform chain, which has no GPU
        // kernel yet; SGS does not change that because the base rule still
        // has to relax on the device.
        if (rule_name == "Cumulant") {
            throw std::invalid_argument(
                "Physics.Dynamics: 'Cumulant' has no GPU kernel yet (with or "
                "without Physics.Sgs); use BGK or CentralMoment with "
                "Execution.Backend=Cuda, or choose CpuSerial/CpuOmp");
        }
    }
}

inline void validate_physics(RepresentationKind representation,
                             LatticeTag lattice,
                             std::string_view dynamics,
                             std::string_view sgs,
                             BackendKind backend,
                             bool has_body_force = false)
{
    validate_physics(representation, lattice,
                     normalize_physics(dynamics, sgs), backend,
                     has_body_force);
}

/// Inter-distribution coupling kinds that a representation may register.
enum class CouplingKind
{
    Pseudopotential,
    Boussinesq,
    PhaseField,
};

struct CouplingInfo
{
    const char *name;
    bool pdf;
    bool moment;
    /// Whether the device Moment path implements this coupling.
    bool moment_cuda;
    /// Why the coupling cannot run on the Moment representation.
    const char *moment_reason;
};

inline constexpr CouplingInfo kCouplingTable[] = {
    {"Pseudopotential", true, false, false,
     "the Moment representation has no Shan-Chen collision sweep or pseudopotential force path"},
    {"Boussinesq", true, true, false,
     "the device Moment kernel applies only a uniform body force; use CpuSerial or CpuOmp"},
    {"PhaseField", true, false, false,
     "the Moment representation has no order-parameter scalar block or phase-field coupling path"},
};

inline constexpr const CouplingInfo *find_coupling(CouplingKind kind)
{
    switch (kind)
    {
    case CouplingKind::Pseudopotential:
        return &kCouplingTable[0];
    case CouplingKind::Boussinesq:
        return &kCouplingTable[1];
    case CouplingKind::PhaseField:
        return &kCouplingTable[2];
    }
    return nullptr;
}

/// Reject a coupling the selected representation or backend cannot apply,
/// naming the configuration field and the concrete reason.
inline void validate_coupling(RepresentationKind representation, CouplingKind kind,
                              BackendKind backend)
{
    const CouplingInfo *info = find_coupling(kind);
    if (info == nullptr)
        throw std::invalid_argument("Physics.Coupling: unknown coupling kind");
    if (representation == RepresentationKind::Pdf)
    {
        if (!info->pdf)
            throw std::invalid_argument("Physics.Coupling: '" + std::string(info->name) +
                                        "' is not supported for the Pdf representation");
        return;
    }
    if (!info->moment)
    {
        throw std::invalid_argument(
            "Physics.Coupling: '" + std::string(info->name) +
            "' is not supported for the Moment representation: " + info->moment_reason);
    }
    if (backend == BackendKind::Cuda && !info->moment_cuda)
    {
        throw std::invalid_argument("Physics.Coupling: '" + std::string(info->name) +
                                    "' with Execution.Backend=Cuda is not supported for the Moment "
                                    "representation: " +
                                    info->moment_reason);
    }
}

/// Model rows record representation restrictions that the collision-rule
/// table cannot express.  A model absent from this table relies on its
/// declared block storage and the assembler's generic checks.
struct ModelInfo
{
    const char *name;
    bool pdf;
    bool moment;
    /// Why the model cannot run on the Moment representation.
    const char *moment_reason;
};

inline constexpr ModelInfo kModelTable[] = {
    {"ThermalConvection", true, false,
     "the Moment path does not implement temperature scalar transport or thermal wall "
     "evolution, so the temperature field would stay a static buoyancy source; use the "
     "Pdf representation"},
};

inline constexpr const ModelInfo *find_model_info(std::string_view name)
{
    for (const auto &model : kModelTable)
        if (std::string_view(model.name) == name)
            return &model;
    return nullptr;
}

/// Reject a model/representation pair before storage or a time step exists.
inline void validate_model_representation(std::string_view model, RepresentationKind representation)
{
    const ModelInfo *info = find_model_info(model);
    if (info == nullptr)
        return;
    if (representation == RepresentationKind::Pdf)
    {
        if (!info->pdf)
            throw std::invalid_argument("Physics.Representation: model '" + std::string(model) +
                                        "' does not support the Pdf representation");
        return;
    }
    if (!info->moment)
        throw std::invalid_argument(
            "Physics.Representation: model '" + std::string(model) +
            "' does not support the Moment representation: " + info->moment_reason);
}

} // namespace opencal::dynamics
