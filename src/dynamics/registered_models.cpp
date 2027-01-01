// ============================================================================
//  registered_models.cpp — static self-registration of PDF collision rules
// ============================================================================
//
//  Every built-in PDF collision composition registers itself into the
//  process-wide `PdfCollisionRegistry` / `ScalarCollisionRegistry` instances
//  from this translation unit.  Pipeline code only sees the abstract lookup
//  declarations in `dynamics/collision_registry.hpp`; adding a collision model
//  means adding a registration unit here, never editing a pipeline header.

#include <OpenCAL/dynamics/registered_models.hpp>

#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice/D3Q7.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/collision/pdf/regularized_collision.hpp>
#include <OpenCAL/dynamics/collision_registry.hpp>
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
#include <OpenCAL/representation/pdf/view.hpp>

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace opencal::dynamics
{

    namespace
    {
        template <typename Lattice> void register_pdf_rules(PdfCollisionRegistry<Lattice> &reg)
        {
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
        }

        template <typename Lattice>
        void register_scalar_rules(ScalarCollisionRegistry<Lattice> &reg)
        {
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
        }

        /// One self-registering object per lattice: construction populates the
        /// process-wide registry before `main` and keeps the registration unit
        /// anchored to the explicitly instantiated lookup functions below.
        template <typename Lattice> struct CollisionRuleRegistration
        {
            CollisionRuleRegistration()
            {
                register_pdf_rules<Lattice>(pdf_collision_registry<Lattice>());
                register_scalar_rules<Lattice>(scalar_collision_registry<Lattice>());
            }
        };

    } // namespace

    template <typename Lattice> PdfCollisionRegistry<Lattice> &pdf_collision_registry()
    {
        return PdfCollisionRegistry<Lattice>::instance();
    }

    template <typename Lattice> ScalarCollisionRegistry<Lattice> &scalar_collision_registry()
    {
        return ScalarCollisionRegistry<Lattice>::instance();
    }

#define OPENCAL_INSTANTIATE_COLLISION_REGISTRY(name)                                               \
    template PdfCollisionRegistry<core::lattice::name> &                                           \
    pdf_collision_registry<core::lattice::name>();                                                 \
    template ScalarCollisionRegistry<core::lattice::name> &                                        \
    scalar_collision_registry<core::lattice::name>();

    OPENCAL_INSTANTIATE_COLLISION_REGISTRY(D2Q5)
    OPENCAL_INSTANTIATE_COLLISION_REGISTRY(D2Q9)
    OPENCAL_INSTANTIATE_COLLISION_REGISTRY(D3Q7)
    OPENCAL_INSTANTIATE_COLLISION_REGISTRY(D3Q19)
    OPENCAL_INSTANTIATE_COLLISION_REGISTRY(D3Q27)

#undef OPENCAL_INSTANTIATE_COLLISION_REGISTRY

    namespace
    {
        const CollisionRuleRegistration<core::lattice::D2Q5> pdf_rules_d2q5;
        const CollisionRuleRegistration<core::lattice::D2Q9> pdf_rules_d2q9;
        const CollisionRuleRegistration<core::lattice::D3Q7> pdf_rules_d3q7;
        const CollisionRuleRegistration<core::lattice::D3Q19> pdf_rules_d3q19;
        const CollisionRuleRegistration<core::lattice::D3Q27> pdf_rules_d3q27;
    } // namespace

} // namespace opencal::dynamics
