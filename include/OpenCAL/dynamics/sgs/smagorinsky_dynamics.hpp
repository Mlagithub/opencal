#pragma once

#include <OpenCAL/dynamics/sgs/sgs_decorator.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::dynamics::sgs {

template <typename Lattice>
class SmagorinskyDynamics : public SgsDecorator<Lattice, SmagorinskySgs> {
public:
    SmagorinskyDynamics(domain::PdfView<Lattice>& pdfs,
                        domain::MacroView& macro,
                        core::real_t omega)
        : SgsDecorator<Lattice, SmagorinskySgs>(pdfs, macro, 1.0 / omega, SmagorinskySgs{}) {}
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IDynamics, SmagorinskyDynamics, core::lattice::D2Q5,
                 (domain::PdfView<core::lattice::D2Q5>&, domain::MacroView&, core::real_t),
                 "Smagorinsky", smagorinsky_d2q5);
OPENCAL_REGISTER(core::IDynamics, SmagorinskyDynamics, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9>&, domain::MacroView&, core::real_t),
                 "Smagorinsky", smagorinsky_d2q9);
OPENCAL_REGISTER(core::IDynamics, SmagorinskyDynamics, core::lattice::D3Q7,
                 (domain::PdfView<core::lattice::D3Q7>&, domain::MacroView&, core::real_t),
                 "Smagorinsky", smagorinsky_d3q7);
OPENCAL_REGISTER(core::IDynamics, SmagorinskyDynamics, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19>&, domain::MacroView&, core::real_t),
                 "Smagorinsky", smagorinsky_d3q19);
OPENCAL_REGISTER(core::IDynamics, SmagorinskyDynamics, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27>&, domain::MacroView&, core::real_t),
                 "Smagorinsky", smagorinsky_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::dynamics::sgs
