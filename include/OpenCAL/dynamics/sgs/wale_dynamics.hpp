#pragma once

#include <OpenCAL/dynamics/sgs/sgs_decorator.hpp>
#include <OpenCAL/dynamics/sgs/wale.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::dynamics::sgs {

template <typename Lattice>
class WaleDynamics : public SgsDecorator<Lattice, WaleSgs> {
public:
    WaleDynamics(domain::PdfView<Lattice>& pdfs,
                 domain::MacroView& macro,
                 core::real_t tau)
        : SgsDecorator<Lattice, WaleSgs>(pdfs, macro, tau, WaleSgs{}) {}

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IDynamics,
            domain::PdfView<Lattice>&, domain::MacroView&,
            core::real_t
        >::instance().regist("Wale", [](auto& p, auto& m, auto omega) {
            return std::make_unique<WaleDynamics>(p, m, 1.0 / omega);
        });
    }();
};

} // namespace opencal::dynamics::sgs
