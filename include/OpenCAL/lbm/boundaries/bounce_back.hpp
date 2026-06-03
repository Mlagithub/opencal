#pragma once

#include <OpenCAL/lbm/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/lbm/domain/field.hpp>
#include <vector>
#include <span>

namespace opencal::lbm::boundaries {

/**
 * @brief Standard Half-Way Bounce-Back boundary condition for rigid non-slip walls.
 * 
 * @tparam ExecutionPolicy The execution policy (e.g. CpuSerial, CpuOmp)
 * @tparam Lattice The lattice descriptor (e.g. D2Q9, D3Q19, D3Q27)
 */
template <typename ExecutionPolicy, typename Lattice>
class BounceBack : public core::IBoundaryProcessor {
public:
    BounceBack(domain::PdfField<Lattice>& pdfs, std::span<const core::Index> indices, 
               core::Index Nx = 0, core::Index Ny = 0, core::Index Nz = 1)
        : pdfs_(pdfs), indices_(indices.begin(), indices.end()), Nx_(Nx), Ny_(Ny), Nz_(Nz) {}

    void apply(int parity) override {
        ExecutionPolicy::execute(indices_, [=, this](core::Index idx) {
            for (int i = 0; i < Lattice::Q; ++i) {
                if (Nx_ > 0 && Ny_ > 0) {
                    // Pull scheme: solid node `idx` reads from fluid node `idx + c_i`
                    // The population `i` from fluid is heading towards solid.
                    // We bounce it back: solid's `opp_i` population becomes fluid's `i` population.
                    int fluid_nx = static_cast<int>(idx % Nx_) + Lattice::cx[i];
                    int fluid_ny = 0;
                    int fluid_nz = 0;
                    core::Index fluid_idx = 0;
                    
                    if constexpr (Lattice::D == 2) {
                        fluid_ny = static_cast<int>(idx / Nx_) + Lattice::cy[i];
                        if (fluid_nx >= 0 && fluid_nx < static_cast<int>(Nx_) && 
                            fluid_ny >= 0 && fluid_ny < static_cast<int>(Ny_)) {
                            fluid_idx = static_cast<core::Index>(fluid_ny * Nx_ + fluid_nx);
                            pdfs_.f(idx, i, parity) = pdfs_.f(fluid_idx, Lattice::opp[i], parity);
                        }
                    } else {
                        core::Index plane = Nx_ * Ny_;
                        fluid_nz = static_cast<int>(idx / plane) + Lattice::cz[i];
                        int rem = static_cast<int>(idx % plane);
                        fluid_ny = (rem / Nx_) + Lattice::cy[i];
                        fluid_nx = (rem % Nx_) + Lattice::cx[i];
                        
                        if (fluid_nx >= 0 && fluid_nx < static_cast<int>(Nx_) && 
                            fluid_ny >= 0 && fluid_ny < static_cast<int>(Ny_) && 
                            fluid_nz >= 0 && fluid_nz < static_cast<int>(Nz_)) {
                            fluid_idx = static_cast<core::Index>(fluid_nz * plane + fluid_ny * Nx_ + fluid_nx);
                            pdfs_.f(idx, i, parity) = pdfs_.f(fluid_idx, Lattice::opp[i], parity);
                        }
                    }
                } else {
                    // Fallback for IN-PLACE bounce-back if no dimensions provided
                    pdfs_.f(idx, Lattice::opp[i], parity) = pdfs_.f(idx, i, parity);
                }
            }
        });
    }

private:
    domain::PdfField<Lattice>& pdfs_;
    std::vector<core::Index> indices_;
    core::Index Nx_, Ny_, Nz_;
};

} // namespace opencal::lbm::boundaries
