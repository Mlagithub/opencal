#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/preprocessing/link_detector.hpp>
#include <vector>
#include <unordered_map>

namespace opencal::lbm::boundaries::wall {

/**
 * @brief Bouzidi interpolated bounce-back for curved boundaries.
 *
 * Replaces staircase (on-grid) bounce-back with sub-grid interpolation,
 * eliminating the O(Δx) stair-step error from curved walls.
 *
 * For each cut-link with q = dist(wall_center, surface) / |c_i|:
 *
 *   q < 0.5 (wall close to fluid):
 *     f_i(wall) = 2q * f_opp[i](fluid)
 *               + (1-2q) * f_opp[i](fluid's_next_neighbor_in_opp[i]_dir)
 *
 *   q >= 0.5 (wall far from fluid):
 *     f_i(wall) = (1/2q) * f_opp[i](fluid)
 *               + ((2q-1)/2q) * f_i(fluid)
 *
 * Reference: Bouzidi et al. (2001), "Momentum transfer of a
 * Boltzmann-lattice fluid with boundaries", Phys. Fluids 13(11):3452.
 *
 * @tparam Lattice  Lattice descriptor.
 */
template <typename Lattice>
class InterpolatedBB : public core::IBoundaryProcessor {
public:
    /**
     * @param pdfs       PdfField.
     * @param Nx,Ny,Nz   Grid dimensions.
     * @param cut_links  Per-wall-node cut-link data from LinkDetector.
     */
    InterpolatedBB(domain::PdfField<Lattice>& pdfs,
                   core::Index Nx, core::Index Ny, core::Index Nz,
                   const std::unordered_map<core::Index, std::vector<preprocessing::CutLink>>& cut_links)
        : pdfs_(pdfs), Nx_(Nx), Ny_(Ny), Nz_(Nz), links_(cut_links)
    {}

    void apply(int parity) override {
        for (const auto& [wall_idx, links] : links_) {
            for (const auto& lk : links) {
                int i = lk.direction;
                float q = lk.q;
                core::Index fluid = lk.fluid_idx;

                // Bouzidi IBB
                core::real_t f_bounced;
                if (q < 0.5f) {
                    // Near-wall: interpolate using fluid and its opp[i] neighbor
                    core::real_t f_opp_fluid = pdfs_.f(fluid, Lattice::opp[i], parity);

                    // Second fluid neighbor: one step FURTHER into the fluid
                    // (direction i goes from wall → fluid,
                    //  so fluid + c_i is deeper into the fluid domain)
                    auto opt_ff = domain::neighbor_index<Lattice>(
                        fluid, i, Nx_, Ny_, Nz_);
                    core::real_t f_opp_ff = opt_ff
                        ? pdfs_.f(*opt_ff, Lattice::opp[i], parity)
                        : f_opp_fluid;  // fallback to fluid value

                    f_bounced = 2.0f * q * f_opp_fluid
                              + (1.0f - 2.0f * q) * f_opp_ff;
                } else {
                    // Far-wall: interpolate using fluid's opp[i] and i
                    core::real_t f_opp_fluid = pdfs_.f(fluid, Lattice::opp[i], parity);
                    core::real_t f_i_fluid    = pdfs_.f(fluid, i, parity);

                    float inv_2q = 1.0f / (2.0f * q);
                    f_bounced = inv_2q * f_opp_fluid
                              + (2.0f * q - 1.0f) * inv_2q * f_i_fluid;
                }

                // Write f_i at the wall (direction the fluid will GATHER)
                pdfs_.f(wall_idx, i, parity) = f_bounced;
            }
        }
    }

private:
    domain::PdfField<Lattice>& pdfs_;
    core::Index Nx_, Ny_, Nz_;
    std::unordered_map<core::Index, std::vector<preprocessing::CutLink>> links_;
};

} // namespace opencal::lbm::boundaries::wall
