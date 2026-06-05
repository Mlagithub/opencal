#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <vector>
#include <span>

namespace opencal::lbm::boundaries {

/**
 * @brief Simple Dirichlet boundary condition setting distributions to equilibrium.
 *
 * @note For production use, prefer NEE or regularized velocity inlet.
 *       This is a first-order scheme suitable only for teaching examples.
 *
 * @tparam Lattice The lattice descriptor (e.g. D2Q9, D3Q19, D3Q27)
 */
template <typename Lattice>
class EquilibriumVelocity : public core::IBoundaryProcessor {
public:
    EquilibriumVelocity(domain::PdfField<Lattice>& pdfs, domain::MacroField& macro,
                        std::span<const core::Index> indices,
                        core::real_t rho_target, core::Vector<core::real_t, Lattice::D> u_target)
        : pdfs_(pdfs), macro_(macro), indices_(indices.begin(), indices.end()),
          rho_target_(rho_target), u_target_(u_target) {}

    void apply(int parity) override {
        for (core::Index idx : indices_) {
            macro_.rho(idx) = rho_target_;
            macro_.template set_velocity<Lattice::D>(idx, u_target_);

            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t feq = dynamics::compute_feq<Lattice>(i, rho_target_, u_target_);
                pdfs_.f(idx, i, parity) = feq;
            }
        }
    }

private:
    domain::PdfField<Lattice>& pdfs_;
    domain::MacroField& macro_;
    std::vector<core::Index> indices_;
    core::real_t rho_target_;
    core::Vector<core::real_t, Lattice::D> u_target_;
};

/**
 * @brief Zero gradient extrapolation boundary condition.
 *
 * @deprecated This class has been extracted to
 *   `boundaries/inlet_outlet/outflow/zero_gradient.hpp` as
 *   `boundaries::inlet_outlet::outflow::ZeroGradientOutlet`.
 *   New code should use that location.  This definition is retained
 *   for backward compatibility only.
 *
 * Copies all distribution functions from the nearest interior neighbor
 * (one cell inward along the surface normal direction).
 *
 * @tparam Lattice The lattice descriptor.
 */
template <typename Lattice>
class ZeroGradientOutlet : public core::IBoundaryProcessor {
public:
    ZeroGradientOutlet(domain::PdfField<Lattice>& pdfs,
                       std::span<const core::Index> indices,
                       int dir_x, int dir_y, int dir_z,
                       core::Index Nx, core::Index Ny, core::Index Nz = 1)
        : pdfs_(pdfs), indices_(indices.begin(), indices.end()),
          dir_x_(dir_x), dir_y_(dir_y), dir_z_(dir_z),
          Nx_(Nx), Ny_(Ny), Nz_(Nz) {}

    void apply(int parity) override {
        for (core::Index idx : indices_) {
            // Compute inner neighbor by stepping one cell inward
            core::Index x, y, z = 0;
            if constexpr (Lattice::D == 2) {
                x = idx % Nx_;
                y = idx / Nx_;
            } else {
                core::Index plane = Nx_ * Ny_;
                z = idx / plane;
                core::Index rem = idx % plane;
                y = rem / Nx_;
                x = rem % Nx_;
            }

            int nx = std::clamp(static_cast<int>(x) - dir_x_, 0, static_cast<int>(Nx_) - 1);
            int ny = std::clamp(static_cast<int>(y) - dir_y_, 0, static_cast<int>(Ny_) - 1);
            int nz = std::clamp(static_cast<int>(z) - dir_z_, 0, static_cast<int>(Nz_) - 1);

            core::Index inner_idx;
            if constexpr (Lattice::D == 2) {
                inner_idx = ny * Nx_ + nx;
            } else {
                inner_idx = nz * (Nx_ * Ny_) + ny * Nx_ + nx;
            }

            for (int i = 0; i < Lattice::Q; ++i) {
                pdfs_.f(idx, i, parity) = pdfs_.f(inner_idx, i, parity);
            }
        }
    }

private:
    domain::PdfField<Lattice>& pdfs_;
    std::vector<core::Index> indices_;
    int dir_x_, dir_y_, dir_z_;
    core::Index Nx_, Ny_, Nz_;
};

} // namespace opencal::lbm::boundaries
