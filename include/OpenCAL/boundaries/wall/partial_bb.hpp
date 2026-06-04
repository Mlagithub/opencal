#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <vector>
#include <span>
#include <optional>

namespace opencal::lbm::boundaries::wall {

/**
 * @brief Partial bounce-back (partial slip) boundary condition.
 *
 * Blends between no-slip bounce-back and free-slip specular reflection
 * using an accommodation coefficient α ∈ [0, 1]:
 *
 *   f_i(wall) = (1 - α) · f_i^bb + α · f_i^specular
 *
 * where:
 *   - α = 0: pure bounce-back (no-slip, maximum drag)
 *   - α = 0.5: equal weighting
 *   - α = 1: pure specular reflection (free-slip, zero drag)
 *
 * This is equivalent to the Maxwell slip boundary condition,
 * commonly used for:
 *   - Micro/nano-scale flows (slip at solid walls)
 *   - Superhydrophobic surfaces
 *   - Turbulent flow over rough walls (wall function approach)
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class PartialBB : public core::IBoundaryProcessor {
public:
    /**
     * @param pdfs         Distribution function field.
     * @param flag_field   Flag field for neighbor classification.
     * @param indices      Boundary node indices.
     * @param Nx,Ny,Nz     Grid dimensions.
     * @param alpha        Accommodation coefficient [0,1].
     *                     0 = no-slip, 1 = free-slip.
     * @param wall_axis    Axis normal to the wall (0=x, 1=y, 2=z).
     *
     * Note: wall_axis is used for the specular reflection component.
     * The bounce-back component uses opp[i] regardless of wall orientation.
     */
    PartialBB(domain::PdfField<Lattice>& pdfs,
              const domain::FlagField& flag_field,
              std::span<const core::Index> indices,
              core::Index Nx, core::Index Ny, core::Index Nz,
              core::real_t alpha,
              int wall_axis)
        : pdfs_(pdfs), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          Nx_(Nx), Ny_(Ny), Nz_(Nz),
          alpha_(alpha), one_minus_alpha_(1.0 - alpha),
          wall_axis_(wall_axis)
    {}

    void apply(int parity) override {
        for (core::Index idx : indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                auto opt_neighbor = domain::neighbor_index<Lattice>(
                    idx, i, Nx_, Ny_, Nz_);

                if (!opt_neighbor) continue;

                // Only process FLUID neighbors
                if (flag_field_.get_flag(*opt_neighbor) != core::NodeFlag::FLUID)
                    continue;

                // Bounce-back component: f_i^bb = f_opp[i](fluid)
                core::real_t f_bb = pdfs_.f(*opt_neighbor, Lattice::opp[i], parity);

                // Specular component: reflect direction
                int refl_dir = reflect_direction(i);
                core::real_t f_spec = pdfs_.f(*opt_neighbor, refl_dir, parity);

                // Blend: f_i(wall) = (1-α)·f_bb + α·f_spec
                pdfs_.f(idx, i, parity) =
                    one_minus_alpha_ * f_bb + alpha_ * f_spec;
            }
        }
    }

    /// Get the accommodation coefficient.
    core::real_t alpha() const { return alpha_; }

    /// Set the accommodation coefficient.
    void set_alpha(core::real_t alpha) {
        alpha_ = alpha;
        one_minus_alpha_ = 1.0 - alpha;
    }

private:
    /**
     * @brief Compute the reflected direction index for specular component.
     */
    int reflect_direction(int i) const {
        int cx = Lattice::cx[i];
        int cy = Lattice::cy[i];
        int cz = (Lattice::D >= 3) ? Lattice::cz[i] : 0;

        // Flip the wall-normal component
        switch (wall_axis_) {
            case 0: cx = -cx; break;
            case 1: cy = -cy; break;
            case 2: cz = -cz; break;
        }

        // Find the direction index
        for (int d = 0; d < Lattice::Q; ++d) {
            if (Lattice::cx[d] == cx && Lattice::cy[d] == cy) {
                if constexpr (Lattice::D >= 3) {
                    if (Lattice::cz[d] == cz) return d;
                } else {
                    return d;
                }
            }
        }

        // Fallback: opposite direction
        return Lattice::opp[i];
    }

    domain::PdfField<Lattice>& pdfs_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> indices_;
    core::Index Nx_, Ny_, Nz_;
    core::real_t alpha_;
    core::real_t one_minus_alpha_;
    int wall_axis_;
};

} // namespace opencal::lbm::boundaries::wall
