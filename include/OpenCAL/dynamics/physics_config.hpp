#pragma once
// ============================================================================
//  physics_config.hpp — normalised Physics.* selection shared by validation
//                        and both representation builders
// ============================================================================
//
//  One YAML spelling must select the same base rule, SGS wrapper and constants
//  regardless of representation or backend.  Keeping the alias mapping and the
//  constant fallback in one parser is what stops the validator and the builders
//  from drifting apart, and what makes an omitted constant produce the same
//  number on the PDF and Moment paths.

#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/sgs/sgs_constants.hpp>

#include <configweave/config.h>
#include <paramweave/parameter.h>

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace opencal::dynamics
{

    inline constexpr const char *kDynamicsValueList =
        "BGK, MRT, TRT, Regularized, Cumulant, CentralMoment, Smagorinsky, Wale";
    inline constexpr const char *kSgsValueList = "None, Smagorinsky, Wale";

    /// Resolved Physics fields.  `dynamics` is always the base collision rule;
    /// an alias spelled in Physics.Dynamics has already been folded into `sgs`.
    struct NormalizedPhysics
    {
        std::string dynamics = "BGK";
        SgsVariant sgs = SgsVariant::None;
        core::real_t smagorinsky_cs = kDefaultSmagorinskyCs;
        core::real_t wale_cw = kDefaultWaleCw;
    };

    inline constexpr std::string_view sgs_variant_name(SgsVariant sgs)
    {
        switch (sgs)
        {
        case SgsVariant::Smagorinsky:
            return "Smagorinsky";
        case SgsVariant::Wale:
            return "Wale";
        case SgsVariant::None:
            break;
        }
        return "None";
    }

    /// Parse one Physics.Sgs value.  An empty value means None, matching the
    /// behaviour of a missing key.
    inline SgsVariant parse_sgs_variant(std::string_view name)
    {
        if (name.empty() || name == "None")
            return SgsVariant::None;
        if (name == "Smagorinsky")
            return SgsVariant::Smagorinsky;
        if (name == "Wale")
            return SgsVariant::Wale;
        throw std::invalid_argument("Physics.Sgs: unknown value '" + std::string(name) +
                                    "'; valid values: " + kSgsValueList);
    }

    /// Normalise the two selection fields and attach the constants.  The alias
    /// Physics.Dynamics = Smagorinsky|Wale is only folded when Physics.Sgs is
    /// None; an explicit wrapper keeps the base rule as spelled so a conflicting
    /// pair is rejected by validation instead of silently overriding one field.
    inline NormalizedPhysics normalize_physics(std::string_view dynamics, std::string_view sgs,
                                               core::real_t smagorinsky_cs = kDefaultSmagorinskyCs,
                                               core::real_t wale_cw = kDefaultWaleCw)
    {
        std::string rule_name(dynamics);
        std::string sgs_name = sgs.empty() ? std::string("None") : std::string(sgs);

        if ((rule_name == "Smagorinsky" || rule_name == "Wale") && sgs_name == "None")
        {
            sgs_name = rule_name;
            rule_name = "BGK";
        }

        NormalizedPhysics result;
        result.dynamics = std::move(rule_name);
        result.sgs = parse_sgs_variant(sgs_name);
        result.smagorinsky_cs = smagorinsky_cs;
        result.wale_cw = wale_cw;
        return result;
    }

    /// Read a scalar Physics.* constant, falling back to the shared default.
    /// Returns the fallback when the key is absent or is not a number.
    inline core::real_t physics_constant_or(const cfg::View &view, std::string_view key,
                                            core::real_t fallback)
    {
        if (auto child = view.lookup(key))
        {
            if (auto value = child->get_number())
                return static_cast<core::real_t>(*value);
        }
        return fallback;
    }

    /// Read and normalise Physics.* from a full configuration root or from the
    /// Physics subtree itself.
    inline NormalizedPhysics parse_physics_config(const cfg::View &view)
    {
        cfg::View physics = view;
        if (auto sub = paramweave::get_if_present<paramweave::PhysicsKey>(view))
            physics = *sub;

        const std::string dynamics =
            paramweave::get_or_default<paramweave::PhysicsDynamicsKey>(physics);
        const std::string sgs = paramweave::get_or_default<paramweave::PhysicsSgsKey>(physics);
        // Direct callers may hand over an unvalidated view whose constant is not
        // numeric; keep the shared fallback instead of failing normalization.
        auto constant_or = [&](const auto &key, core::real_t fallback)
        {
            auto value = paramweave::try_get(physics, key);
            if (value)
                return static_cast<core::real_t>(*value);
            return fallback;
        };
        const core::real_t smagorinsky_cs =
            constant_or(paramweave::PhysicsSmagorinskycsKey{}, kDefaultSmagorinskyCs);
        const core::real_t wale_cw = constant_or(paramweave::PhysicsWalecwKey{}, kDefaultWaleCw);

        return normalize_physics(dynamics, sgs, smagorinsky_cs, wale_cw);
    }

} // namespace opencal::dynamics
