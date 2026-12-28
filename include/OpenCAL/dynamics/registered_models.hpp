#pragma once
// ============================================================================
//  registered_models.hpp — PDF collision registry and scheme factories
// ============================================================================
//
//  Selection of a collision rule is a cold-path lookup: the registry maps a
//  configuration name to the PDF collision operator implementation, and the
//  factory wraps that operator in the pull scheme.  The scheme therefore holds
//  only the type-erased operator interface; no dynamics subclass is registered.
//
//  Rule availability is read from `capability_table.hpp`; the registry never
//  keeps a second lattice/SGS list of its own.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/collision/pdf/regularized_collision.hpp>
#include <OpenCAL/dynamics/combinator/add_sgs.hpp>
#include <OpenCAL/dynamics/combinator/add_source.hpp>
#include <OpenCAL/dynamics/combinator/lift_to_moment_space.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/force/guo_force.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_bgk.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential_source.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/scalar_bgk_collision.hpp>
#include <OpenCAL/dynamics/pdf_collision_operator.hpp>
#include <OpenCAL/dynamics/physics_config.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/dynamics/transform/central_moment_transform.hpp>
#include <OpenCAL/dynamics/transform/cumulant_transform.hpp>
#include <OpenCAL/dynamics/transform/mrt_transform.hpp>
#include <OpenCAL/dynamics/transform/phase_mrt_transform.hpp>
#include <OpenCAL/dynamics/transform/trt_transform.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <any>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace opencal::dynamics
{

    // ── Type-erased operator contracts ──────────────────────────────────────

    template <typename Lattice>
    using PdfOperator = core::ICollisionOperator<opencal::representation::pdf::PdfView<Lattice>,
                                                 PdfCollisionContext<Lattice>>;

    // ── Collision compositions ──────────────────────────────────────────────
    //
    //  A base collision is the operator that sits inside ComposedCollision.  SGS
    //  is applied to that base operator before the composition is built, so the
    //  force source (when present) still wraps the SGS-modified relaxation time.

    template <typename Lattice>
    using BgkSource = AddSource<BgkCollision<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice>
    using BgkGuoCollision = ComposedCollision<Lattice, BgkSource<Lattice>>;

    template <typename Lattice>
    using MrtBase = LiftToMomentSpace<BgkCollision<Lattice>, MrtTransform<Lattice>>;

    template <typename Lattice> using MrtCollision = ComposedCollision<Lattice, MrtBase<Lattice>>;

    template <typename Lattice>
    using TrtBase = LiftToMomentSpace<BgkCollision<Lattice>, TrtTransform<Lattice>>;

    template <typename Lattice> using TrtCollision = ComposedCollision<Lattice, TrtBase<Lattice>>;

    template <typename Lattice>
    using RegularizedCollisionComposition =
        ComposedCollision<Lattice, RegularizedCollision<Lattice>>;

    template <typename Lattice>
    using CumulantBase = LiftToMomentSpace<BgkCollision<Lattice>, CumulantTransform<Lattice>>;

    template <typename Lattice>
    using CumulantCollision = ComposedCollision<Lattice, CumulantBase<Lattice>>;

    template <typename Lattice>
    using CentralMomentBase =
        LiftToMomentSpace<BgkCollision<Lattice>, CentralMomentTransform<Lattice>>;

    template <typename Lattice>
    using CentralMomentCollision = ComposedCollision<Lattice, CentralMomentBase<Lattice>>;

    // Every distribution-space collision reads its body force through the same
    // Guo source, so a force is handled identically regardless of the relaxation
    // rule underneath it.
    template <typename Lattice>
    using MrtForce = AddSource<MrtBase<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice>
    using TrtForce = AddSource<TrtBase<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice>
    using RegularizedForce = AddSource<RegularizedCollision<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice>
    using CumulantForce = AddSource<CumulantBase<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice>
    using CentralMomentForce = AddSource<CentralMomentBase<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice, typename Sgs>
    using BgkSgsCollision = ComposedCollision<Lattice, AddSGS<BgkSource<Lattice>, Sgs, Lattice>>;

    template <typename Lattice>
    using SmagorinskyCollision = BgkSgsCollision<Lattice, SmagorinskySgs>;

    template <typename Lattice> using WaleCollision = BgkSgsCollision<Lattice, WaleSgs>;

    template <typename Lattice>
    using PhaseMrtCollision =
        ComposedCollision<Lattice,
                          LiftToMomentSpace<BgkCollision<Lattice>, PhaseMrtTransform<Lattice>>>;

    // ── Registries ─────────────────────────────────────────────────────────

    template <typename Lattice> const auto &pdf_collision_registry()
    {
        using registry_t = core::Registry<std::string, std::unique_ptr<PdfOperator<Lattice>>,
                                          opencal::representation::pdf::MacroView &, core::real_t>;

        static const bool initialized = []
        {
            auto &reg = registry_t::instance();
            using view_t = opencal::representation::pdf::MacroView;
            using real_t = core::real_t;

            // One rule registers its plain key and, on lattices where the LES
            // wrappers are implemented, the two orthogonal "rule+Sgs" keys.  The
            // factory resolves Dynamics and Sgs independently, so a wrapper never
            // becomes a second Dynamics name.
            auto register_rule = [&](const std::string &name, auto base_op)
            {
                using Op = decltype(base_op);
                using Plain = ComposedCollision<Lattice, Op>;
                reg.regist(name,
                           [](view_t &macro, real_t omega) -> std::unique_ptr<PdfOperator<Lattice>>
                           {
                               return std::make_unique<PdfCollisionOperator<Lattice, Plain>>(
                                   macro, Plain(omega));
                           });

                if constexpr (rule_supports(RepresentationKind::Pdf, lattice_tag_of<Lattice>,
                                            "Smagorinsky"))
                {
                    using SmagorinskyOp =
                        ComposedCollision<Lattice, AddSGS<Op, SmagorinskySgs, Lattice>>;
                    reg.regist(
                        name + "+Smagorinsky",
                        [](view_t &macro, real_t omega) -> std::unique_ptr<PdfOperator<Lattice>>
                        {
                            return std::make_unique<PdfCollisionOperator<Lattice, SmagorinskyOp>>(
                                macro, SmagorinskyOp(omega));
                        });

                    using WaleOp = ComposedCollision<Lattice, AddSGS<Op, WaleSgs, Lattice>>;
                    reg.regist(
                        name + "+Wale",
                        [](view_t &macro, real_t omega) -> std::unique_ptr<PdfOperator<Lattice>>
                        {
                            return std::make_unique<PdfCollisionOperator<Lattice, WaleOp>>(
                                macro, WaleOp(omega));
                        });
                }
            };

            if constexpr (rule_supports(RepresentationKind::Pdf, lattice_tag_of<Lattice>, "BGK"))
            {
                register_rule("BGK", BgkSource<Lattice>{});
            }
            if constexpr (rule_supports(RepresentationKind::Pdf, lattice_tag_of<Lattice>, "MRT"))
            {
                register_rule("MRT", MrtForce<Lattice>{});
            }
            if constexpr (rule_supports(RepresentationKind::Pdf, lattice_tag_of<Lattice>, "TRT"))
            {
                register_rule("TRT", TrtForce<Lattice>{});
            }
            if constexpr (rule_supports(RepresentationKind::Pdf, lattice_tag_of<Lattice>,
                                        "Regularized"))
            {
                register_rule("Regularized", RegularizedForce<Lattice>{});
            }
            if constexpr (rule_supports(RepresentationKind::Pdf, lattice_tag_of<Lattice>,
                                        "Cumulant"))
            {
                register_rule("Cumulant", CumulantForce<Lattice>{});
            }
            if constexpr (rule_supports(RepresentationKind::Pdf, lattice_tag_of<Lattice>,
                                        "CentralMoment"))
            {
                register_rule("CentralMoment", CentralMomentForce<Lattice>{});
            }

            // Compatibility aliases: these names already denote BGK plus the LES
            // wrapper, so they are registered as complete compositions.
            if constexpr (rule_supports(RepresentationKind::Pdf, lattice_tag_of<Lattice>,
                                        "Smagorinsky"))
            {
                reg.regist("Smagorinsky",
                           [](view_t &macro, real_t omega) -> std::unique_ptr<PdfOperator<Lattice>>
                           {
                               return std::make_unique<
                                   PdfCollisionOperator<Lattice, SmagorinskyCollision<Lattice>>>(
                                   macro, SmagorinskyCollision<Lattice>(omega));
                           });
                reg.regist("Wale",
                           [](view_t &macro, real_t omega) -> std::unique_ptr<PdfOperator<Lattice>>
                           {
                               return std::make_unique<
                                   PdfCollisionOperator<Lattice, WaleCollision<Lattice>>>(
                                   macro, WaleCollision<Lattice>(omega));
                           });
            }

            if constexpr (std::is_same_v<Lattice, core::lattice::D2Q9>)
            {
                reg.regist("PhaseMRT",
                           [](view_t &macro, real_t omega) -> std::unique_ptr<PdfOperator<Lattice>>
                           {
                               return std::make_unique<
                                   PdfCollisionOperator<Lattice, PhaseMrtCollision<Lattice>>>(
                                   macro, PhaseMrtCollision<Lattice>(omega));
                           });
            }

            return true;
        }();
        (void)initialized;
        return registry_t::instance();
    }

    template <typename Lattice> const auto &scalar_collision_registry()
    {
        using registry_t =
            core::Registry<std::string, std::unique_ptr<PdfOperator<Lattice>>,
                           opencal::representation::pdf::ScalarView &,
                           opencal::representation::pdf::MacroView *,
                           const opencal::representation::pdf::MacroView &, core::real_t>;

        static const bool initialized = []
        {
            auto &reg = registry_t::instance();
            if constexpr (std::is_same_v<Lattice, core::lattice::D2Q5> ||
                          std::is_same_v<Lattice, core::lattice::D3Q7>)
            {
                reg.regist("ThermalBGK",
                           [](opencal::representation::pdf::ScalarView &temperature,
                              opencal::representation::pdf::MacroView * /*block_macro*/,
                              const opencal::representation::pdf::MacroView &fluid_macro,
                              core::real_t omega) -> std::unique_ptr<PdfOperator<Lattice>>
                           {
                               return std::make_unique<thermal::ThermalBgkOperator<Lattice>>(
                                   temperature, fluid_macro, omega);
                           });
            }

            if constexpr (std::is_same_v<Lattice, core::lattice::D2Q9> ||
                          std::is_same_v<Lattice, core::lattice::D3Q19> ||
                          std::is_same_v<Lattice, core::lattice::D3Q27>)
            {
                using ScalarSource = AddSource<ScalarBgkCollision<Lattice>,
                                               ChemicalPotentialSource<Lattice>, Lattice>;
                using ScalarComposition = ComposedCollision<Lattice, ScalarSource>;
                reg.regist(
                    "PhaseFieldScalar",
                    [](opencal::representation::pdf::ScalarView & /*order_parameter*/,
                       opencal::representation::pdf::MacroView *block_macro,
                       const opencal::representation::pdf::MacroView & /*fluid*/,
                       core::real_t omega) -> std::unique_ptr<PdfOperator<Lattice>>
                    {
                        if (!block_macro)
                        {
                            throw std::invalid_argument(
                                "PhaseFieldScalar: the block needs a macro view");
                        }
                        return std::make_unique<PdfCollisionOperator<Lattice, ScalarComposition>>(
                            *block_macro, ScalarComposition(omega));
                    });
            }
            return true;
        }();
        (void)initialized;
        return registry_t::instance();
    }

    // ── Scheme factories ───────────────────────────────────────────────────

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
