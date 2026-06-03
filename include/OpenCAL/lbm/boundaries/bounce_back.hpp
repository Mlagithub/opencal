#pragma once

#include <OpenCAL/lbm/boundaries/interface.hpp>
#include <OpenCAL/lbm/domain/field.hpp>
#include <OpenCAL/lbm/backend/cpu_serial.hpp>

namespace opencal::lbm::boundaries {

/**
 * @brief Standard Half-Way Bounce-Back boundary condition for rigid non-slip walls.
 * 
 * Reflections the incoming particle distribution functions back to where they came from.
 * 
 * @tparam Lattice The lattice descriptor (e.g. D2Q9)
 */
template <typename Lattice>
class BounceBack : public IBoundaryProcessor {
public:
    BounceBack(domain::PdfField<Lattice>& pdfs, core::Index Nx = 0, core::Index Ny = 0) : pdfs_(pdfs), Nx_(Nx), Ny_(Ny) {}

    void process_batch(std::span<const core::Index> indices, int current_parity) override {
        const int next_parity = 1 - current_parity;

        backend::CpuSerial::execute(indices, [&](core::Index idx) {
            for (int i = 0; i < Lattice::Q; ++i) {
                if (Nx_ > 0 && Ny_ > 0) {
                    core::real_t incoming = pdfs_.f(idx, i, next_parity);
                    int fluid_nx = static_cast<int>(idx % Nx_) + Lattice::cx[Lattice::opp[i]];
                    int fluid_ny = static_cast<int>(idx / Nx_) + Lattice::cy[Lattice::opp[i]];
                    
                    if (fluid_nx >= 0 && fluid_nx < static_cast<int>(Nx_) && fluid_ny >= 0 && fluid_ny < static_cast<int>(Ny_)) {
                        core::Index fluid_idx = fluid_ny * Nx_ + fluid_nx;
                        pdfs_.f(fluid_idx, Lattice::opp[i], next_parity) = incoming;
                    }
                } else {
                    // Fallback for IN-PLACE bounce-back if no dimensions provided
                    pdfs_.f(idx, Lattice::opp[i], next_parity) = pdfs_.f(idx, i, current_parity);
                }
            }
        });
    }

private:
    domain::PdfField<Lattice>& pdfs_;
    core::Index Nx_, Ny_;
};

} // namespace opencal::lbm::boundaries
