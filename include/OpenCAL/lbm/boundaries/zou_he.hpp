#pragma once

#include <OpenCAL/lbm/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/lbm/domain/field.hpp>
#include <vector>
#include <span>

namespace opencal::lbm::boundaries {

/**
 * @brief Zou-He Velocity Boundary Condition for D2Q9 (West Inlet / Flow pointing East).
 * 
 * Implements the non-equilibrium extrapolation method by Zou and He for a specified
 * macroscopic velocity on the West boundary (x = 0).
 * 
 * @tparam ExecutionPolicy The execution policy (e.g. CpuSerial, CpuOmp)
 * @tparam Lattice The lattice descriptor (e.g. D2Q9)
 */
template <typename ExecutionPolicy, typename Lattice>
class ZouHeVelocityWest : public core::IBoundaryProcessor {
public:
    ZouHeVelocityWest(domain::PdfField<Lattice>& pdfs, domain::MacroField& macro, 
                      std::span<const core::Index> indices, core::real_t ux, core::real_t uy)
        : pdfs_(pdfs), macro_(macro), indices_(indices.begin(), indices.end()), ux_target_(ux), uy_target_(uy) {}

    void apply(int next_parity) override {
        ExecutionPolicy::execute(indices_, [=, this](core::Index idx) {
            // For a west boundary, after streaming, the unknown distributions are:
            // f1 (East), f5 (North-East), f8 (South-East).
            // The known distributions are f0, f2, f3, f4, f6, f7.
            // We assume streaming has already written to `next_parity` for the knowns.
            
            core::real_t f0 = pdfs_.f(idx, 0, next_parity);
            core::real_t f2 = pdfs_.f(idx, 2, next_parity);
            core::real_t f3 = pdfs_.f(idx, 3, next_parity);
            core::real_t f4 = pdfs_.f(idx, 4, next_parity);
            core::real_t f6 = pdfs_.f(idx, 6, next_parity);
            core::real_t f7 = pdfs_.f(idx, 7, next_parity);

            // Compute density from knowns and target velocity
            // rho = (f0 + f2 + f4 + 2*(f3 + f6 + f7)) / (1.0 - ux_target_)
            core::real_t rho = (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / (1.0 - ux_target_);
            
            // Apply Zou-He equations for the unknowns
            core::real_t f1 = f3 + (2.0 / 3.0) * rho * ux_target_;
            core::real_t f5 = f7 - 0.5 * (f2 - f4) + (1.0 / 6.0) * rho * ux_target_ + 0.5 * rho * uy_target_;
            core::real_t f8 = f6 + 0.5 * (f2 - f4) + (1.0 / 6.0) * rho * ux_target_ - 0.5 * rho * uy_target_;

            // Save back macroscopic state
            macro_.rho(idx) = rho;
            macro_.ux(idx) = ux_target_;
            macro_.uy(idx) = uy_target_;

            // Write back corrected distributions in next_parity
            pdfs_.f(idx, 1, next_parity) = f1;
            pdfs_.f(idx, 5, next_parity) = f5;
            pdfs_.f(idx, 8, next_parity) = f8;
        });
    }

private:
    domain::PdfField<Lattice>& pdfs_;
    domain::MacroField& macro_;
    std::vector<core::Index> indices_;
    core::real_t ux_target_;
    core::real_t uy_target_;
};

/**
 * @brief Zou-He Velocity Boundary Condition for D2Q9 (North Inlet / Flow pointing South).
 * 
 * Implements the non-equilibrium extrapolation method by Zou and He for a specified
 * macroscopic velocity on the North boundary (y = Ny - 1).
 * 
 * @tparam ExecutionPolicy The execution policy (e.g. CpuSerial, CpuOmp)
 * @tparam Lattice The lattice descriptor (e.g. D2Q9)
 */
template <typename ExecutionPolicy, typename Lattice>
class ZouHeVelocityNorth : public core::IBoundaryProcessor {
public:
    ZouHeVelocityNorth(domain::PdfField<Lattice>& pdfs, domain::MacroField& macro, 
                       std::span<const core::Index> indices, core::real_t ux, core::real_t uy, 
                       core::Index Nx = 0, core::Index Ny = 0)
        : pdfs_(pdfs), macro_(macro), indices_(indices.begin(), indices.end()), ux_target_(ux), uy_target_(uy), Nx_(Nx), Ny_(Ny) {}

    void apply(int next_parity) override {
        ExecutionPolicy::execute(indices_, [=, this](core::Index idx) {
            core::real_t f0 = pdfs_.f(idx, 0, next_parity);
            core::real_t f1 = pdfs_.f(idx, 1, next_parity);
            core::real_t f2 = pdfs_.f(idx, 2, next_parity);
            core::real_t f3 = pdfs_.f(idx, 3, next_parity);
            core::real_t f5 = pdfs_.f(idx, 5, next_parity);
            core::real_t f6 = pdfs_.f(idx, 6, next_parity);

            core::real_t rho = (f0 + f1 + f3 + 2.0 * (f2 + f5 + f6)) / (1.0 + uy_target_);
            
            core::real_t f4 = f2 - (2.0 / 3.0) * rho * uy_target_;
            core::real_t f7 = f5 + 0.5 * (f1 - f3) - 0.5 * rho * ux_target_ - (1.0 / 6.0) * rho * uy_target_;
            core::real_t f8 = f6 - 0.5 * (f1 - f3) + 0.5 * rho * ux_target_ - (1.0 / 6.0) * rho * uy_target_;

            macro_.rho(idx) = rho;
            macro_.ux(idx) = ux_target_;
            macro_.uy(idx) = uy_target_;

            pdfs_.f(idx, 4, next_parity) = f4;
            pdfs_.f(idx, 7, next_parity) = f7;
            pdfs_.f(idx, 8, next_parity) = f8;
        });
    }

private:
    domain::PdfField<Lattice>& pdfs_;
    domain::MacroField& macro_;
    std::vector<core::Index> indices_;
    core::real_t ux_target_;
    core::real_t uy_target_;
    core::Index Nx_, Ny_;
};

} // namespace opencal::lbm::boundaries
