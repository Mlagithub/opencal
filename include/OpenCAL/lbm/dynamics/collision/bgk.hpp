#pragma once

#include <OpenCAL/lbm/dynamics/interface.hpp>
#include <OpenCAL/lbm/dynamics/macroscopic.hpp>
#include <OpenCAL/lbm/dynamics/equilibrium.hpp>
#include <OpenCAL/lbm/domain/field.hpp>
#include <OpenCAL/lbm/backend/cpu_serial.hpp>
#include <OpenCAL/lbm/io/logger.hpp>

namespace opencal::lbm::dynamics::collision {

/**
 * @brief Standard Bhatnagar-Gross-Krook (BGK) Single Relaxation Time collision operator.
 * 
 * @tparam Lattice The lattice descriptor (e.g., D2Q9)
 */
template <typename Lattice>
class BgkDynamics : public IDynamics {
public:
    BgkDynamics(domain::PdfField<Lattice>& pdfs, domain::MacroField& macro, core::real_t omega, core::Index Nx = 0, core::Index Ny = 0)
        : pdfs_(pdfs), macro_(macro), omega_(omega), Nx_(Nx), Ny_(Ny) {}

    void collide_and_stream_batch(std::span<const core::Index> indices, int current_parity) override {
        const int next_parity = 1 - current_parity;
        
        backend::CpuSerial::execute(indices, [&](core::Index idx) {
            
            auto read_f = [&](int i) { return pdfs_.f(idx, i, current_parity); };

            core::real_t rho = compute_rho<Lattice>(read_f);
            core::real_t ux, uy;
            compute_velocity<Lattice>(read_f, rho, ux, uy);

            ASSERT_LBM_STABLE(rho, ux*ux + uy*uy, Lattice::cs_sq);

            macro_.rho(idx) = rho;
            macro_.ux(idx) = ux;
            macro_.uy(idx) = uy;
            
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t fi = read_f(i);
                core::real_t feq = compute_feq<Lattice>(i, rho, ux, uy);
                
                core::real_t f_post = fi - omega_ * (fi - feq);
                
                if (Nx_ > 0 && Ny_ > 0) {
                    int nx = static_cast<int>(idx % Nx_) + Lattice::cx[i];
                    int ny = static_cast<int>(idx / Nx_) + Lattice::cy[i];
                    
                    if (nx >= 0 && nx < static_cast<int>(Nx_) && ny >= 0 && ny < static_cast<int>(Ny_)) {
                        core::Index neighbor_idx = ny * Nx_ + nx;
                        pdfs_.f(neighbor_idx, i, next_parity) = f_post;
                    } else {
                        // Half-way bounce-back for walls
                        pdfs_.f(idx, Lattice::opp[i], next_parity) = f_post;
                    }
                } else {
                    pdfs_.f(idx, i, next_parity) = f_post;
                }
            }
        });
    }

private:
    domain::PdfField<Lattice>& pdfs_;
    domain::MacroField& macro_;
    core::real_t omega_;
    core::Index Nx_;
    core::Index Ny_;
};

} // namespace opencal::lbm::dynamics::collision
