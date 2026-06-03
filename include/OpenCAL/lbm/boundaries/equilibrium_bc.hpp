#pragma once

#include <OpenCAL/lbm/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/lbm/domain/field.hpp>
#include <OpenCAL/lbm/dynamics/equilibrium.hpp>
#include <vector>
#include <span>

namespace opencal::lbm::boundaries {

/**
 * @brief Simple Dirichlet boundary condition setting distributions to equilibrium.
 */
template <typename ExecutionPolicy, typename Lattice>
class EquilibriumVelocity : public core::IBoundaryProcessor {
public:
    EquilibriumVelocity(domain::PdfField<Lattice>& pdfs, domain::MacroField& macro,
                        std::span<const core::Index> indices,
                        core::real_t rho_target, core::Vector<core::real_t, Lattice::D> u_target)
        : pdfs_(pdfs), macro_(macro), indices_(indices.begin(), indices.end()),
          rho_target_(rho_target), u_target_(u_target) {}

    void apply(int parity) override {
        ExecutionPolicy::execute(indices_, [=, this](core::Index idx) {
            macro_.rho(idx) = rho_target_;
            if constexpr (Lattice::D == 2) {
                macro_.ux(idx) = u_target_[0];
                macro_.uy(idx) = u_target_[1];
            } else if constexpr (Lattice::D == 3) {
                macro_.ux(idx) = u_target_[0];
                macro_.uy(idx) = u_target_[1];
                macro_.uz(idx) = u_target_[2];
            }

            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t feq = dynamics::compute_feq<Lattice>(i, rho_target_, u_target_);
                pdfs_.f(idx, i, parity) = feq;
            }
        });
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
 */
template <typename ExecutionPolicy, typename Lattice>
class ZeroGradientOutlet : public core::IBoundaryProcessor {
public:
    ZeroGradientOutlet(domain::PdfField<Lattice>& pdfs, std::span<const core::Index> indices,
                       int dir_x, int dir_y, int dir_z, core::Index Nx, core::Index Ny, core::Index Nz = 1)
        : pdfs_(pdfs), indices_(indices.begin(), indices.end()),
          dir_x_(dir_x), dir_y_(dir_y), dir_z_(dir_z), Nx_(Nx), Ny_(Ny), Nz_(Nz) {}

    void apply(int parity) override {
        ExecutionPolicy::execute(indices_, [=, this](core::Index idx) {
            int nx = static_cast<int>(idx % Nx_) - dir_x_;
            int ny = 0, nz = 0;
            
            if constexpr (Lattice::D == 2) {
                ny = static_cast<int>(idx / Nx_) - dir_y_;
            } else {
                core::Index plane = Nx_ * Ny_;
                nz = static_cast<int>(idx / plane) - dir_z_;
                int rem = static_cast<int>(idx % plane);
                ny = (rem / Nx_) - dir_y_;
            }

            if (nx < 0) nx = 0; if (nx >= static_cast<int>(Nx_)) nx = Nx_ - 1;
            if (ny < 0) ny = 0; if (ny >= static_cast<int>(Ny_)) ny = Ny_ - 1;
            if (nz < 0) nz = 0; if (nz >= static_cast<int>(Nz_)) nz = Nz_ - 1;

            core::Index inner_idx = 0;
            if constexpr (Lattice::D == 2) {
                inner_idx = ny * Nx_ + nx;
            } else {
                inner_idx = nz * (Nx_ * Ny_) + ny * Nx_ + nx;
            }

            for (int i = 0; i < Lattice::Q; ++i) {
                pdfs_.f(idx, i, parity) = pdfs_.f(inner_idx, i, parity);
            }
        });
    }

private:
    domain::PdfField<Lattice>& pdfs_;
    std::vector<core::Index> indices_;
    int dir_x_, dir_y_, dir_z_;
    core::Index Nx_, Ny_, Nz_;
};

} // namespace opencal::lbm::boundaries
