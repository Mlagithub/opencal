#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field.hpp>
#include <span>

namespace opencal::lbm::boundaries::inlet_outlet::pressure_bc {

/**
 * @brief NEE-based pressure boundary condition.
 *
 * Symmetric to velocity_inlet/nee.hpp: the known quantity is rho (pressure)
 * instead of velocity.  Velocity is extrapolated from the interior domain.
 *
 * TODO: Phase 5+ — implement apply() following the NEE pressure scheme.
 *
 * @tparam Lattice The lattice descriptor.
 */
template <typename Lattice>
class NeePressureBC : public core::IBoundaryProcessor {
public:
    NeePressureBC(domain::PdfField<Lattice>& /*pdfs*/,
                  domain::MacroField& /*macro*/,
                  std::span<const core::Index> /*indices*/,
                  core::real_t /*rho_target*/,
                  core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/ = 1)
    {
        // TODO: Phase 5+ implementation
    }

    void apply(int /*parity*/) override {
        // TODO: implement NEE pressure boundary condition
    }
};

} // namespace opencal::lbm::boundaries::inlet_outlet::pressure_bc
