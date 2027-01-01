#pragma once
// ============================================================================
//  pdf_scheme_factory.hpp — PullEngine factories backed by collision registries
// ============================================================================
//
//  Lives in the scheme layer so dynamics/ stays free of any dependency on
//  scheme/pdf_scheme.hpp.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/collision_registry.hpp>
#include <OpenCAL/dynamics/physics_config.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <any>
#include <memory>
#include <string>

namespace opencal::dynamics
{

    /// Build the pull scheme around the fluid collision selected by `Dynamics`
    /// and the optional `Sgs` wrapper.
    inline std::unique_ptr<core::IPdfEngine> create_fluid_scheme(
        LatticeTag tag, const std::string &collision_type, const std::string &sgs,
        BackendKind backend, std::any &pdf_any, opencal::representation::pdf::MacroView &macro,
        core::real_t omega, bool has_body_force = false)
    {
        // PhaseMRT is a multiphase composition chosen by the phase-field model,
        // not a user-facing Dynamics value; it has no capability row.
        std::string rule = collision_type;
        std::string sgs_name = sgs.empty() ? std::string("None") : sgs;
        if (collision_type != "PhaseMRT")
        {
            const NormalizedPhysics normalized = normalize_physics(collision_type, sgs);
            validate_physics(RepresentationKind::Pdf, tag, normalized, backend, has_body_force);
            rule = normalized.dynamics;
            sgs_name = std::string(sgs_variant_name(normalized.sgs));
        }
        std::string key = rule;
        if (sgs_name != "None")
            key += "+" + sgs_name;

        std::unique_ptr<core::IPdfEngine> result;
        opencal::dispatch_by_lattice(
            tag,
            [&](auto lat)
            {
                using L = typename decltype(lat)::type;
                auto &pdf = std::any_cast<opencal::representation::pdf::PdfView<L> &>(pdf_any);
                auto op = pdf_collision_registry<L>().create(key, macro, omega);
                result = std::make_unique<scheme::PullEngine<L>>(pdf, std::move(op));
            });
        return result;
    }

    /// Build the pull scheme around the scalar collision named by `collision_type`.
    /// Scalar collisions are model-owned (thermal, phase-field) and are not part of
    /// the fluid Dynamics/Sgs capability matrix.
    inline std::unique_ptr<core::IPdfEngine> create_scalar_scheme(
        LatticeTag tag, const std::string &collision_type, std::any &pdf_any,
        opencal::representation::pdf::ScalarView &scalar,
        opencal::representation::pdf::MacroView *block_macro,
        const opencal::representation::pdf::MacroView &fluid_macro, core::real_t omega)
    {
        std::unique_ptr<core::IPdfEngine> result;
        opencal::dispatch_by_lattice(
            tag,
            [&](auto lat)
            {
                using L = typename decltype(lat)::type;
                auto &pdf = std::any_cast<opencal::representation::pdf::PdfView<L> &>(pdf_any);
                auto op = scalar_collision_registry<L>().create(collision_type, scalar, block_macro,
                                                                fluid_macro, omega);
                result = std::make_unique<scheme::PullEngine<L>>(pdf, std::move(op));
            });
        return result;
    }

} // namespace opencal::dynamics
