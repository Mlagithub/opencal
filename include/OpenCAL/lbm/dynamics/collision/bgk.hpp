#pragma once

#include <OpenCAL/lbm/core/interfaces/IDynamics.hpp>
#include <OpenCAL/lbm/dynamics/macroscopic.hpp>
#include <OpenCAL/lbm/dynamics/equilibrium.hpp>
#include <OpenCAL/lbm/domain/field.hpp>
#include <OpenCAL/lbm/core/math/vector.hpp>
#include <OpenCAL/lbm/io/logger.hpp>
#include <array>

namespace opencal::lbm::dynamics::collision {

/**
 * @brief Bhatnagar-Gross-Krook (BGK) Single Relaxation Time collision operator.
 * 
 * Implemented using a Pull (gather) streaming pattern for conflict-free parallel execution.
 * 
 * @tparam ExecutionPolicy Execution policy (e.g. CpuSerial, CpuOmp)
 * @tparam Lattice The lattice descriptor (e.g. D2Q9, D3Q19, D3Q27)
 */
template <typename ExecutionPolicy, typename Lattice>
class BgkDynamics : public core::IDynamics {
public:
    BgkDynamics(domain::PdfField<Lattice>& pdfs, domain::MacroField& macro, core::real_t omega, 
                 core::Index Nx = 0, core::Index Ny = 0, core::Index Nz = 1)
        : pdfs_(pdfs), macro_(macro), omega_(omega), Nx_(Nx), Ny_(Ny), Nz_(Nz) {}

    void collide_and_stream_batch(std::span<const core::Index> indices, int current_parity) override {
        const int next_parity = 1 - current_parity;
        
        ExecutionPolicy::execute(indices, [=, this](core::Index idx) {
            std::array<core::real_t, Lattice::Q> f_in;
            
            // Pull step: gather populations from neighbors in the opposite direction of velocity
            for (int i = 0; i < Lattice::Q; ++i) {
                core::Index neighbor_idx = get_neighbor_idx(idx, i);
                if (neighbor_idx != static_cast<core::Index>(-1)) {
                    f_in[i] = pdfs_.f(neighbor_idx, i, current_parity);
                } else {
                    // Half-way bounce-back fallback for domain boundaries
                    f_in[i] = pdfs_.f(idx, Lattice::opp[i], current_parity);
                }
            }
            
            auto f_accessor = [&](int i) { return f_in[i]; };
            core::real_t rho = compute_rho<Lattice>(f_accessor);
            core::Vector<core::real_t, Lattice::D> u = compute_velocity<Lattice>(f_accessor, rho);
            
            // Write macroscopic state
            macro_.rho(idx) = rho;
            macro_.template set_velocity<Lattice::D>(idx, u);
            
            // Collide and write locally
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t feq = compute_feq<Lattice>(i, rho, u);
                pdfs_.f(idx, i, next_parity) = f_in[i] - omega_ * (f_in[i] - feq);
            }
        });
    }

private:
    inline core::Index get_neighbor_idx(core::Index idx, int i) const {
        if constexpr (Lattice::D == 2) {
            if (Nx_ == 0 || Ny_ == 0) return static_cast<core::Index>(-1);
            int nx = static_cast<int>(idx % Nx_) - Lattice::cx[i];
            int ny = static_cast<int>(idx / Nx_) - Lattice::cy[i];
            if (nx >= 0 && nx < static_cast<int>(Nx_) && ny >= 0 && ny < static_cast<int>(Ny_)) {
                return static_cast<core::Index>(ny * Nx_ + nx);
            }
        } else {
            if (Nx_ == 0 || Ny_ == 0) return static_cast<core::Index>(-1);
            core::Index plane = Nx_ * Ny_;
            int nz = static_cast<int>(idx / plane) - Lattice::cz[i];
            nz = (nz % static_cast<int>(Nz_) + static_cast<int>(Nz_)) % static_cast<int>(Nz_); // Periodic in Z
            int rem = static_cast<int>(idx % plane);
            int ny = (rem / Nx_) - Lattice::cy[i];
            int nx = (rem % Nx_) - Lattice::cx[i];
            if (nx >= 0 && nx < static_cast<int>(Nx_) && 
                ny >= 0 && ny < static_cast<int>(Ny_) && 
                nz >= 0 && nz < static_cast<int>(Nz_)) {
                return static_cast<core::Index>(nz * plane + ny * Nx_ + nx);
            }
        }
        return static_cast<core::Index>(-1);
    }

    domain::PdfField<Lattice>& pdfs_;
    domain::MacroField& macro_;
    core::real_t omega_;
    core::Index Nx_;
    core::Index Ny_;
    core::Index Nz_;
};

} // namespace opencal::lbm::dynamics::collision
