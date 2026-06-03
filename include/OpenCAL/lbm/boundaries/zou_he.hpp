#pragma once

#include <OpenCAL/lbm/boundaries/interface.hpp>
#include <OpenCAL/lbm/domain/field.hpp>
#include <OpenCAL/lbm/backend/cpu_serial.hpp>

namespace opencal::lbm::boundaries {

/**
 * @brief Zou-He Velocity Boundary Condition for D2Q9 (West Inlet / Flow pointing East).
 * 
 * Implements the non-equilibrium extrapolation method by Zou and He for a specified
 * macroscopic velocity on the West boundary (x = 0).
 */
template <typename Lattice>
class ZouHeVelocityWest : public IBoundaryProcessor {
public:
    ZouHeVelocityWest(domain::PdfField<Lattice>& pdfs, domain::MacroField& macro, core::real_t ux, core::real_t uy)
        : pdfs_(pdfs), macro_(macro), ux_target_(ux), uy_target_(uy) {}

    void process_batch(std::span<const core::Index> indices, int current_parity) override {

        backend::CpuSerial::execute(indices, [&](core::Index idx) {
            // For a west boundary, after streaming, the unknown distributions are:
            // f1 (East), f5 (North-East), f8 (South-East).
            // The known distributions are f0, f2, f3, f4, f6, f7.
            // We assume streaming has already written to `current_parity` for the knowns.
            
            core::real_t f0 = pdfs_.f(idx, 0, current_parity);
            core::real_t f2 = pdfs_.f(idx, 2, current_parity);
            core::real_t f3 = pdfs_.f(idx, 3, current_parity);
            core::real_t f4 = pdfs_.f(idx, 4, current_parity);
            core::real_t f6 = pdfs_.f(idx, 6, current_parity);
            core::real_t f7 = pdfs_.f(idx, 7, current_parity);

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

            // In our current design, collision writes to next_parity. Boundary conditions 
            // should probably also prepare next_parity or modify current_parity before collision.
            // Assuming boundary conditions are applied AFTER stream, but BEFORE the next collision:
            pdfs_.f(idx, 1, current_parity) = f1;
            pdfs_.f(idx, 5, current_parity) = f5;
            pdfs_.f(idx, 8, current_parity) = f8;
        });
    }

private:
    domain::PdfField<Lattice>& pdfs_;
    domain::MacroField& macro_;
    core::real_t ux_target_;
    core::real_t uy_target_;
};

/**
 * @brief Zou-He Velocity Boundary Condition for D2Q9 (North Inlet / Flow pointing South).
 * 
 * Implements the non-equilibrium extrapolation method by Zou and He for a specified
 * macroscopic velocity on the North boundary (y = Ny - 1).
 */
template <typename Lattice>
class ZouHeVelocityNorth : public IBoundaryProcessor {
public:
    ZouHeVelocityNorth(domain::PdfField<Lattice>& pdfs, domain::MacroField& macro, core::real_t ux, core::real_t uy, core::Index Nx = 0, core::Index Ny = 0)
        : pdfs_(pdfs), macro_(macro), ux_target_(ux), uy_target_(uy), Nx_(Nx), Ny_(Ny) {}

    void process_batch(std::span<const core::Index> indices, int current_parity) override {
        const int next_parity = 1 - current_parity;

        backend::CpuSerial::execute(indices, [&](core::Index idx) {
            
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
    core::real_t ux_target_;
    core::real_t uy_target_;
    core::Index Nx_, Ny_;
};

} // namespace opencal::lbm::boundaries
