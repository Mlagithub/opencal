#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <vector>

namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc {

/**
 * @brief Anti-Bounce-Back boundary condition for pressure (density) boundaries.
 *
 * For a given target density ρ_target, the anti-bounce-back reconstructs
 * unknown populations as:
 *
 *   f_i(wall) = -f_opp[i](fluid) + 2 * w_i * ρ_target * [equilibrium correction terms]
 *
 * or equivalently for practical implementation on a West boundary:
 *   f_unknown = -f_known_opposite + f_eq_i(ρ_target, u_interior)
 *
 * This is the density analog of the standard (velocity) bounce-back.
 * See: Ginzburg & d'Humières (2003), "Multireflection boundary conditions
 * for lattice Boltzmann models", Phys. Rev. E 68, 066614.
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class AntiBounceBackWest : public DistributionBoundaryCondition {
public:
    AntiBounceBackWest(opencal::representation::pdf::PdfView<Lattice>& pdfs,
                       opencal::representation::pdf::MacroView& macro,
                       core::span<const core::Index> indices,
                       core::real_t rho_target)
        : pdfs_(pdfs), macro_(macro),
          indices_(indices.begin(), indices.end()),
          rho_target_(rho_target) {}

    void apply(core::StepStage stage, core::span<const core::Index> /*nodes*/, const core::BoundaryContext& context) override {
        if (stage != core::StepStage::ApplyBoundary) return;
        const int parity = context.parity;
        for (core::Index idx : indices_) {
            // Read interior velocity (we use it to compute f_eq for unknown directions)
            core::real_t ux = macro_.ux(idx);
            core::real_t uy = macro_.uy(idx);

            // Known populations (post-streaming) at this boundary
            core::real_t f0 = pdfs_.f(idx, 0, parity);
            core::real_t f2 = pdfs_.f(idx, 2, parity);
            core::real_t f4 = pdfs_.f(idx, 4, parity);

            // Anti-bounce-back for unknown directions (1, 5, 8 on West boundary)
            // f_unknown = -f_known + f_eq(ρ_target, u_interior)

            // Direction 1 (East): opp=3, c_1=(1,0)
            core::real_t f3 = pdfs_.f(idx, 3, parity);
            core::real_t feq1 = Lattice::w[1] * rho_target_ * (1.0 + ux / Lattice::cs_sq
                + 0.5 * (ux * ux) / (Lattice::cs_sq * Lattice::cs_sq)
                - 0.5 * (ux * ux + uy * uy) / Lattice::cs_sq);
            pdfs_.f(idx, 1, parity) = -f3 + 2.0 * feq1;

            // Direction 5 (NE): opp=7, c_5=(1,1)
            core::real_t f7 = pdfs_.f(idx, 7, parity);
            core::real_t cu5 = ux + uy;
            core::real_t feq5 = Lattice::w[5] * rho_target_ * (1.0 + cu5 / Lattice::cs_sq
                + 0.5 * (cu5 * cu5) / (Lattice::cs_sq * Lattice::cs_sq)
                - 0.5 * (ux * ux + uy * uy) / Lattice::cs_sq);
            pdfs_.f(idx, 5, parity) = -f7 + 2.0 * feq5;

            // Direction 8 (SE): opp=6, c_8=(1,-1)
            core::real_t f6 = pdfs_.f(idx, 6, parity);
            core::real_t cu8 = ux - uy;
            core::real_t feq8 = Lattice::w[8] * rho_target_ * (1.0 + cu8 / Lattice::cs_sq
                + 0.5 * (cu8 * cu8) / (Lattice::cs_sq * Lattice::cs_sq)
                - 0.5 * (ux * ux + uy * uy) / Lattice::cs_sq);
            pdfs_.f(idx, 8, parity) = -f6 + 2.0 * feq8;

            // Store boundary density and velocity
            macro_.rho(idx) = rho_target_;
        }
    }

private:
    opencal::representation::pdf::PdfView<Lattice>& pdfs_;
    opencal::representation::pdf::MacroView& macro_;
    std::vector<core::Index> indices_;
    core::real_t rho_target_;
};

} // namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc
