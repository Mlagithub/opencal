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
                        core::real_t tau,
                        core::Index Nx, core::Index Ny, core::Index Nz = 1)
        : SgsDecorator<Lattice, SmagorinskySgs>(pdfs, macro, tau, Nx, Ny, Nz, SmagorinskySgs{}) {}

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IDynamics,
            domain::PdfView<Lattice>&, domain::MacroView&,
            core::real_t,
            core::Index, core::Index, core::Index
        >::instance().regist("Smagorinsky", [](auto& p, auto& m, auto omega, auto Nx, auto Ny, auto Nz) {
            return std::make_unique<SmagorinskyDynamics>(p, m, 1.0 / omega, Nx, Ny, Nz);
        });
    }();
};

} // namespace opencal::dynamics::sgs
