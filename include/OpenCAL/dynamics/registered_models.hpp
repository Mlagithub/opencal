#pragma once
// ============================================================================
//  registered_models.hpp — PDF collision registry and scheme factories
// ============================================================================
//
//  Selection of a collision rule is a cold-path lookup: the registry maps a
//  configuration name to the PDF collision operator implementation, and the
//  factory wraps that operator in the pull scheme.  The scheme therefore holds
//  only the type-erased operator interface; no dynamics subclass is registered.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/collision/pdf/regularized_collision.hpp>
#include <OpenCAL/dynamics/combinator/add_force.hpp>
#include <OpenCAL/dynamics/combinator/add_sgs.hpp>
#include <OpenCAL/dynamics/combinator/add_source.hpp>
#include <OpenCAL/dynamics/combinator/lift_to_moment_space.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/force/guo_force.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential_source.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/scalar_bgk_collision.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/zcs_bgk_collision.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/zcs_force.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_bgk.hpp>
#include <OpenCAL/dynamics/pdf_collision_operator.hpp>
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

namespace opencal::dynamics {

// ── Type-erased operator contracts ──────────────────────────────────────

template <typename Lattice>
using PdfOperator =
    core::ICollisionOperator<opencal::representation::pdf::PdfView<Lattice>,
                             PdfCollisionContext<Lattice>>;

// ── Collision compositions ──────────────────────────────────────────────

template <typename Lattice>
using BgkGuoCollision = ComposedCollision<
    Lattice, AddForce<BgkCollision<Lattice>, GuoForce<Lattice>, Lattice>>;

template <typename Lattice>
using MrtCollision = ComposedCollision<
    Lattice, LiftToMomentSpace<BgkCollision<Lattice>, MrtTransform<Lattice>>>;

template <typename Lattice>
using TrtCollision = ComposedCollision<
    Lattice, LiftToMomentSpace<BgkCollision<Lattice>, TrtTransform<Lattice>>>;

template <typename Lattice>
using RegularizedCollisionComposition =
    ComposedCollision<Lattice, RegularizedCollision<Lattice>>;

template <typename Lattice>
using CumulantCollision = ComposedCollision<
    Lattice,
    LiftToMomentSpace<BgkCollision<Lattice>, CumulantTransform<Lattice>>>;

template <typename Lattice>
using CentralMomentCollision = ComposedCollision<
    Lattice,
    LiftToMomentSpace<BgkCollision<Lattice>, CentralMomentTransform<Lattice>>>;

template <typename Lattice>
using SmagorinskyCollision = ComposedCollision<
    Lattice, AddSGS<BgkCollision<Lattice>, SmagorinskySgs, Lattice>>;

template <typename Lattice>
using WaleCollision = ComposedCollision<
    Lattice, AddSGS<BgkCollision<Lattice>, WaleSgs, Lattice>>;

template <typename Lattice>
using ZcsGuoCollision = ComposedCollision<
    Lattice, AddForce<ZcsBgkCollision<Lattice>, ZcsForce<Lattice>, Lattice>>;

template <typename Lattice>
using PhaseMrtCollision = ComposedCollision<
    Lattice,
    LiftToMomentSpace<BgkCollision<Lattice>, PhaseMrtTransform<Lattice>>>;

// ── Registries ─────────────────────────────────────────────────────────

template <typename Lattice>
const auto& pdf_collision_registry()
{
    using registry_t = core::Registry<
        std::string, std::unique_ptr<PdfOperator<Lattice>>,
        opencal::representation::pdf::MacroView&, core::real_t>;

    static const bool initialized = [] {
        auto& reg = registry_t::instance();
        using view_t = opencal::representation::pdf::MacroView;
        using real_t = core::real_t;

        reg.regist("BGK",
                [](view_t& macro, real_t omega)
                    -> std::unique_ptr<PdfOperator<Lattice>> {
                    return std::make_unique<
                        PdfCollisionOperator<Lattice, BgkGuoCollision<Lattice>>>(
                        macro, BgkGuoCollision<Lattice>(omega));
                });

        constexpr bool is_full =
            std::is_same_v<Lattice, core::lattice::D2Q9> ||
            std::is_same_v<Lattice, core::lattice::D3Q19> ||
            std::is_same_v<Lattice, core::lattice::D3Q27>;
        constexpr bool is_sgs =
            std::is_same_v<Lattice, core::lattice::D2Q9> ||
            std::is_same_v<Lattice, core::lattice::D3Q19>;

        if constexpr (is_full) {
            reg.regist("MRT",
                    [](view_t& macro, real_t omega)
                        -> std::unique_ptr<PdfOperator<Lattice>> {
                        return std::make_unique<
                            PdfCollisionOperator<Lattice, MrtCollision<Lattice>>>(
                            macro, MrtCollision<Lattice>(omega));
                    });
            reg.regist("TRT",
                    [](view_t& macro, real_t omega)
                        -> std::unique_ptr<PdfOperator<Lattice>> {
                        return std::make_unique<
                            PdfCollisionOperator<Lattice, TrtCollision<Lattice>>>(
                            macro, TrtCollision<Lattice>(omega));
                    });
            reg.regist("Regularized",
                    [](view_t& macro, real_t omega)
                        -> std::unique_ptr<PdfOperator<Lattice>> {
                        return std::make_unique<PdfCollisionOperator<
                            Lattice, RegularizedCollisionComposition<Lattice>>>(
                            macro,
                            RegularizedCollisionComposition<Lattice>(omega));
                    });
            reg.regist("Cumulant",
                    [](view_t& macro, real_t omega)
                        -> std::unique_ptr<PdfOperator<Lattice>> {
                        return std::make_unique<PdfCollisionOperator<
                            Lattice, CumulantCollision<Lattice>>>(
                            macro, CumulantCollision<Lattice>(omega));
                    });
            reg.regist("CentralMoment",
                    [](view_t& macro, real_t omega)
                        -> std::unique_ptr<PdfOperator<Lattice>> {
                        return std::make_unique<PdfCollisionOperator<
                            Lattice, CentralMomentCollision<Lattice>>>(
                            macro, CentralMomentCollision<Lattice>(omega));
                    });
        }

        if constexpr (is_sgs) {
            reg.regist("Smagorinsky",
                    [](view_t& macro, real_t omega)
                        -> std::unique_ptr<PdfOperator<Lattice>> {
                        return std::make_unique<PdfCollisionOperator<
                            Lattice, SmagorinskyCollision<Lattice>>>(
                            macro, SmagorinskyCollision<Lattice>(omega));
                    });
            reg.regist("Wale",
                    [](view_t& macro, real_t omega)
                        -> std::unique_ptr<PdfOperator<Lattice>> {
                        return std::make_unique<
                            PdfCollisionOperator<Lattice,
                                                 WaleCollision<Lattice>>>(
                            macro, WaleCollision<Lattice>(omega));
                    });
            reg.regist("ZCS_Guo",
                    [](view_t& macro, real_t omega)
                        -> std::unique_ptr<PdfOperator<Lattice>> {
                        return std::make_unique<PdfCollisionOperator<
                            Lattice, ZcsGuoCollision<Lattice>>>(
                            macro, ZcsGuoCollision<Lattice>(omega));
                    });
        }

        if constexpr (std::is_same_v<Lattice, core::lattice::D2Q9>) {
            reg.regist("PhaseMRT",
                    [](view_t& macro, real_t omega)
                        -> std::unique_ptr<PdfOperator<Lattice>> {
                        return std::make_unique<PdfCollisionOperator<
                            Lattice, PhaseMrtCollision<Lattice>>>(
                            macro, PhaseMrtCollision<Lattice>(omega));
                    });
        }

        return true;
    }();
    (void)initialized;
    return registry_t::instance();
}

template <typename Lattice>
const auto& scalar_collision_registry()
{
    using registry_t = core::Registry<
        std::string, std::unique_ptr<PdfOperator<Lattice>>,
        opencal::representation::pdf::ScalarView&,
        opencal::representation::pdf::MacroView*,
        const opencal::representation::pdf::MacroView&, core::real_t>;

    static const bool initialized = [] {
        auto& reg = registry_t::instance();
        if constexpr (std::is_same_v<Lattice, core::lattice::D2Q5> ||
                      std::is_same_v<Lattice, core::lattice::D3Q7>) {
            reg.regist(
                "ThermalBGK",
                [](opencal::representation::pdf::ScalarView& temperature,
                   opencal::representation::pdf::MacroView* /*block_macro*/,
                   const opencal::representation::pdf::MacroView& fluid_macro,
                   core::real_t omega)
                    -> std::unique_ptr<PdfOperator<Lattice>> {
                    return std::make_unique<thermal::ThermalBgkOperator<Lattice>>(
                        temperature, fluid_macro, omega);
                });
        }

        if constexpr (std::is_same_v<Lattice, core::lattice::D2Q9> ||
                      std::is_same_v<Lattice, core::lattice::D3Q19> ||
                      std::is_same_v<Lattice, core::lattice::D3Q27>) {
            using ScalarSource = AddSource<ScalarBgkCollision<Lattice>,
                                           ChemicalPotentialSource<Lattice>,
                                           Lattice>;
            using ScalarComposition = ComposedCollision<Lattice, ScalarSource>;
            reg.regist(
                "PhaseFieldScalar",
                [](opencal::representation::pdf::ScalarView& /*order_parameter*/,
                   opencal::representation::pdf::MacroView* block_macro,
                   const opencal::representation::pdf::MacroView& /*fluid*/,
                   core::real_t omega)
                    -> std::unique_ptr<PdfOperator<Lattice>> {
                    if (!block_macro) {
                        throw std::invalid_argument(
                            "PhaseFieldScalar: the block needs a macro view");
                    }
                    return std::make_unique<PdfCollisionOperator<
                        Lattice, ScalarComposition>>(
                        *block_macro, ScalarComposition(omega));
                });
        }
        return true;
    }();
    (void)initialized;
    return registry_t::instance();
}

// ── Scheme factories ───────────────────────────────────────────────────

/// Build the pull scheme around the fluid collision named by `collision_type`.
inline std::unique_ptr<core::IStepScheme> create_fluid_scheme(
    LatticeTag tag,
    const std::string& collision_type,
    std::any& pdf_any,
    opencal::representation::pdf::MacroView& macro,
    core::real_t omega)
{
    std::unique_ptr<core::IStepScheme> result;
    opencal::dispatch_by_lattice(tag, [&](auto lat) {
        using L = typename decltype(lat)::type;
        auto& pdf = std::any_cast<opencal::representation::pdf::PdfView<L>&>(
            pdf_any);
        auto op = pdf_collision_registry<L>().create(collision_type, macro,
                                                     omega);
        result = std::make_unique<scheme::PullEngine<L>>(pdf, std::move(op));
    });
    return result;
}

/// Build the pull scheme around the scalar collision named by `collision_type`.
inline std::unique_ptr<core::IStepScheme> create_scalar_scheme(
    LatticeTag tag,
    const std::string& collision_type,
    std::any& pdf_any,
    opencal::representation::pdf::ScalarView& scalar,
    opencal::representation::pdf::MacroView* block_macro,
    const opencal::representation::pdf::MacroView& fluid_macro,
    core::real_t omega)
{
    std::unique_ptr<core::IStepScheme> result;
    opencal::dispatch_by_lattice(tag, [&](auto lat) {
        using L = typename decltype(lat)::type;
        auto& pdf = std::any_cast<opencal::representation::pdf::PdfView<L>&>(
            pdf_any);
        auto op = scalar_collision_registry<L>().create(
            collision_type, scalar, block_macro, fluid_macro, omega);
        result = std::make_unique<scheme::PullEngine<L>>(pdf, std::move(op));
    });
    return result;
}

} // namespace opencal::dynamics
