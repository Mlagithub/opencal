#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/force_field.hpp>

namespace opencal::lbm::boundaries::ibm {

/**
 * @brief Immersed Boundary Method — body-force coupling.
 *
 * Unlike bounce-back family boundaries, IBM applies a body-force source term
 * to the Navier-Stokes equation rather than reconstructing missing f_i.
 *
 * This is a placeholder stub. Full implementation requires:
 * - Lagrangian marker point management
 * - Spreading/interpolation kernels (Roma, Peskin, etc.)
 * - Per-timestep marker position updates
 *
 * @tparam Lattice
 */
template <typename Lattice>
class IbmBoundary : public core::IBoundaryProcessor {
public:
    IbmBoundary(domain::PdfField<Lattice>& /*pdfs*/,
                domain::MacroField& /*macro*/,
                domain::ForceField& /*force*/)
    {
        // TODO: Phase 9 or later milestone
    }

    void apply(int /*parity*/) override {
        // TODO: implement IBM force spreading
    }
};

} // namespace opencal::lbm::boundaries::ibm
