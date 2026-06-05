#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field.hpp>
#include <span>

namespace opencal::lbm::boundaries::inlet_outlet::velocity_inlet {

/**
 * @brief Regularized velocity inlet boundary condition.
 *
 * Based on the NEE framework, replaces the non-equilibrium extrapolation
 * with a regularized reconstruction that retains more moment information
 * via Hermite projection in the relaxation step.
 *
 * TODO: Phase 5+ — implement apply() following the regularized scheme.
 *
 * @tparam Lattice The lattice descriptor.
 */
template <typename Lattice>
class RegularizedVelocityInlet : public core::IBoundaryProcessor {
public:
    RegularizedVelocityInlet(domain::PdfField<Lattice>& /*pdfs*/,
                             domain::MacroField& /*macro*/,
                             std::span<const core::Index> /*indices*/,
                             core::Vector<core::real_t, Lattice::D> /*u_target*/,
                             core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/ = 1)
    {
        // TODO: Phase 5+ implementation
    }

    void apply(int /*parity*/) override {
        // TODO: implement regularized velocity inlet
    }
};

} // namespace opencal::lbm::boundaries::inlet_outlet::velocity_inlet
