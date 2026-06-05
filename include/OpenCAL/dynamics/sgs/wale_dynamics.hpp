#pragma once

#include <OpenCAL/dynamics/sgs/sgs_decorator.hpp>
#include <OpenCAL/dynamics/sgs/wale.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::dynamics::sgs {

template <typename Lattice>
class WaleDynamics : public SgsDecorator<Lattice, WaleSgs> {
public:
    WaleDynamics(domain::PdfField<Lattice>& pdfs,
                 domain::MacroField& macro,
                 core::real_t tau,
                 core::Index Nx, core::Index Ny, core::Index Nz = 1)
        : SgsDecorator<Lattice, WaleSgs>(pdfs, macro, tau, Nx, Ny, Nz, WaleSgs{}) {}

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IDynamics,
            domain::PdfField<Lattice>&, domain::MacroField&,
            core::real_t,
            core::Index, core::Index, core::Index
        >::instance().regist("Wale", [](auto& p, auto& m, auto omega, auto Nx, auto Ny, auto Nz) {
            return std::make_unique<WaleDynamics>(p, m, 1.0 / omega, Nx, Ny, Nz);
        });
    }();
};

} // namespace opencal::dynamics::sgs
