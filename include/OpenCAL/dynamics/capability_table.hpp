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

inline constexpr const char* kDynamicsValueList =
    "BGK, MRT, TRT, Regularized, Cumulant, CentralMoment, Smagorinsky, Wale";
inline constexpr const char* kSgsValueList = "None, Smagorinsky, Wale";

constexpr const RuleInfo* find_rule(std::string_view name)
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
                             std::string_view dynamics,
                             std::string_view sgs,
                             BackendKind backend,
                             bool has_body_force = false)
{
    std::string rule_name(dynamics);
    std::string sgs_name = sgs.empty() ? std::string("None") : std::string(sgs);

    // "Smagorinsky"/"Wale" as Dynamics are compatibility aliases for the base
    // rule plus that LES wrapper.  Normalise before checking, so the alias and
    // the orthogonal spelling follow the same path.
    if ((rule_name == "Smagorinsky" || rule_name == "Wale") &&
        sgs_name == "None") {
        sgs_name = rule_name;
        rule_name = "BGK";
    }

    if (sgs_name != "None" && sgs_name != "Smagorinsky" && sgs_name != "Wale") {
        throw std::invalid_argument(
            "Physics.Sgs: unknown value '" + sgs_name + "'; valid values: " +
            kSgsValueList);
    }

    const RuleInfo* rule = find_rule(rule_name);
    if (rule == nullptr) {
        throw std::invalid_argument(
            "Physics.Dynamics: unknown value '" + rule_name +
            "'; valid values: " + kDynamicsValueList);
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

    if (sgs_name != "None") {
        if (representation == RepresentationKind::Moment) {
            throw std::invalid_argument(
                "Physics.Sgs: '" + sgs_name +
                "' is not available for the Moment representation; use None");
        }
        if (!rule->supports_sgs) {
            throw std::invalid_argument(
                "Physics.Sgs: '" + sgs_name + "' cannot be layered on rule '" +
                rule_name + "'; use BGK, MRT, TRT, Regularized, Cumulant or "
                "CentralMoment as the base rule");
        }
        if (!rule_supports(RepresentationKind::Pdf, lattice, sgs_name)) {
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

    if (backend == BackendKind::Cuda && sgs_name != "None") {
        throw std::invalid_argument(
            "Execution.Backend: the GPU path does not apply an LES wrapper; "
            "use CpuSerial or CpuOmp, or set Physics.Sgs to None");
    }

    if (representation == RepresentationKind::Moment &&
        backend == BackendKind::Cuda) {
        // S1 设备后端只实现 BGK 与 CentralMoment 的松弛：Cumulant 需要完整
        // 的 cumulant 变换链，仍留在 CPU 上。
        if (rule_name == "Cumulant") {
            throw std::invalid_argument(
                "Physics.Dynamics: 'Cumulant' has no GPU kernel yet; use BGK "
                "or CentralMoment with Execution.Backend=Cuda, or choose "
                "CpuSerial/CpuOmp");
        }
    }
}

} // namespace opencal::dynamics
