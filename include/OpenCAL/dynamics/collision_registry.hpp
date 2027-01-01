#pragma once
// ============================================================================
//  collision_registry.hpp — type-erased PDF collision rule registries
// ============================================================================
//
//  The pipeline selects a collision rule by name through these registries.
//  Only the abstract lookup interface lives here; the concrete rules are
//  registered in `src/dynamics/registered_models.cpp`, so adding a collision
//  model never requires editing a pipeline header.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/pdf_collision_operator.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <memory>
#include <string>

namespace opencal::dynamics
{

    template <typename Lattice>
    using PdfOperator = core::ICollisionOperator<opencal::representation::pdf::PdfView<Lattice>,
                                                 PdfCollisionContext<Lattice>>;

    /// Fluid collision rules keyed by "Dynamics[+Sgs]".
    template <typename Lattice>
    using PdfCollisionRegistry =
        core::Registry<std::string, std::unique_ptr<PdfOperator<Lattice>>,
                       opencal::representation::pdf::MacroView &, core::real_t>;

    /// Scalar collision rules keyed by the model-owned collision name.
    template <typename Lattice>
    using ScalarCollisionRegistry =
        core::Registry<std::string, std::unique_ptr<PdfOperator<Lattice>>,
                       opencal::representation::pdf::ScalarView &,
                       opencal::representation::pdf::MacroView *,
                       const opencal::representation::pdf::MacroView &, core::real_t>;

    /// Process-wide registries, populated at static-initialization time by the
    /// self-registration units in the dynamics library.
    template <typename Lattice> PdfCollisionRegistry<Lattice> &pdf_collision_registry();

    template <typename Lattice> ScalarCollisionRegistry<Lattice> &scalar_collision_registry();

} // namespace opencal::dynamics
