#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <vector>
#include <optional>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/boundaries/wall/moving_wall_op.hpp>

namespace opencal::boundaries::wall {

/**
 * @brief Momentum-augmented half-way bounce-back for moving no-slip walls.
 *
 * In the Pull scheme, the fluid GATHERS f_i from the wall when the neighbor
 * along gather_dir = opp[i] is the wall.  Therefore the moving wall must
 * set f_i (the direction pointing FROM the wall TO the fluid):
 *
 *   f_i(wall) = f_opp[i](fluid) + 2 * w_i * rho * (c_i · u_w) / cs_sq
 *
 * Only FLUID neighbors are processed — wall-to-wall directions are skipped.
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class MovingWall : public core::IBoundaryProcessor {
public:
    MovingWall(domain::PdfView<Lattice>& pdfs,
               domain::MacroView& macro,
               const domain::FlagField& flag_field,
               core::span<const core::Index> indices,
               const core::Vector<core::real_t, Lattice::D>& wall_u)
        : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          wall_u_(wall_u)
    {}

    /// Factory constructor (matches IBoundaryProcessor ComponentFactory signature)
    MovingWall(domain::PdfView<Lattice>& pdfs,
               domain::MacroView& macro,
               const domain::FlagField& flag_field,
               core::span<const core::Index> indices,
               const preprocessing::ZoneDescriptor& zd,
               core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/)
        : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          wall_u_{}
    {
        for (int d = 0; d < Lattice::D && d < 3; ++d)
            wall_u_[d] = static_cast<core::real_t>(zd.velocity[d]);
    }

    void apply(int parity) override {
        for (core::Index idx : indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                auto opt_neighbor = domain::BlockDomain::neighbor_static<Lattice>(
                    idx, i, pdfs_.nx(), pdfs_.ny(), pdfs_.nz());

                if (!opt_neighbor) continue;

                // Only process FLUID neighbors (not other wall nodes)
                if (flag_field_.get_flag(*opt_neighbor) != core::NodeFlag::FLUID)
                    continue;

                core::Index fluid_idx = *opt_neighbor;

                // Use shared MovingWallOp for per-direction math (Phase 1)
                MovingWallOp<Lattice> op;
                op.wall_u[0] = wall_u_[0];
                op.wall_u[1] = (Lattice::D > 1) ? wall_u_[1] : core::real_t(0);
                op.wall_u[2] = (Lattice::D > 2) ? wall_u_[2] : core::real_t(0);

                core::real_t f_opp = pdfs_.f(fluid_idx, Lattice::opp[i], parity);
                core::real_t rho = macro_.rho(fluid_idx);
                pdfs_.f(idx, i, parity) = op.apply(i, f_opp, rho);
            }
        }
    }

private:
    domain::PdfView<Lattice>& pdfs_;
    domain::MacroView& macro_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> indices_;
    core::Vector<core::real_t, Lattice::D> wall_u_;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IBoundaryProcessor, MovingWall, core::lattice::D2Q5,
                 (domain::PdfView<core::lattice::D2Q5>&, domain::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "MovingWall", mw_d2q5);
OPENCAL_REGISTER(core::IBoundaryProcessor, MovingWall, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9>&, domain::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "MovingWall", mw_d2q9);
OPENCAL_REGISTER(core::IBoundaryProcessor, MovingWall, core::lattice::D3Q7,
                 (domain::PdfView<core::lattice::D3Q7>&, domain::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "MovingWall", mw_d3q7);
OPENCAL_REGISTER(core::IBoundaryProcessor, MovingWall, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19>&, domain::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "MovingWall", mw_d3q19);
OPENCAL_REGISTER(core::IBoundaryProcessor, MovingWall, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27>&, domain::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "MovingWall", mw_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::wall
