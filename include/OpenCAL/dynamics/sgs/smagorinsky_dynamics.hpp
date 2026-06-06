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
                        core::real_t tau)
        : SgsDecorator<Lattice, SmagorinskySgs>(pdfs, macro, tau, SmagorinskySgs{}) {}

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IDynamics,
            domain::PdfView<Lattice>&, domain::MacroView&,
            core::real_t
        >::instance().regist("Smagorinsky", [](auto& p, auto& m, auto omega) {
            return std::make_unique<SmagorinskyDynamics>(p, m, 1.0 / omega);
        });
    }();
};

} // namespace opencal::dynamics::sgs
