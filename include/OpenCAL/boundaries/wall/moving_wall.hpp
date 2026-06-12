#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <vector>
#include <span>
#include <optional>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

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
               std::span<const core::Index> indices,
               const core::Vector<core::real_t, Lattice::D>& wall_u)
        : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          wall_u_(wall_u)
    {}

    /// Factory constructor (matches IBoundaryProcessor ComponentFactory signature)
    MovingWall(domain::PdfView<Lattice>& pdfs,
               domain::MacroView& macro,
               const domain::FlagField& flag_field,
               std::span<const core::Index> indices,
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
                auto opt_neighbor = domain::neighbor_index<Lattice>(
                    idx, i, pdfs_.nx(), pdfs_.ny(), pdfs_.nz());

                if (!opt_neighbor) continue;

                // Only process FLUID neighbors (not other wall nodes)
                if (flag_field_.get_flag(*opt_neighbor) != core::NodeFlag::FLUID)
                    continue;

                core::Index fluid_idx = *opt_neighbor;

                // Standard half-way bounce-back: fluid population
                // heading TOWARD the wall (opp[i]) bounces back.
                core::real_t f_bounce =
                    pdfs_.f(fluid_idx, Lattice::opp[i], parity);

                // Density from the fluid neighbor
                core::real_t rho = macro_.rho(fluid_idx);

                // c_i · u_w — dot product for the direction being SET at the wall
                core::real_t cu = 0;
                for (int d = 0; d < Lattice::D; ++d)
                    cu += static_cast<core::real_t>(Lattice::c[i][d]) * wall_u_[d];

                // Momentum correction
                core::real_t correction =
                    2.0 * Lattice::w[i] * rho * cu / Lattice::cs_sq;

                // Set f_i at the wall (direction the fluid will GATHER)
                pdfs_.f(idx, i, parity) = f_bounce + correction;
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
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "MovingWall", mw_d2q5);
OPENCAL_REGISTER(core::IBoundaryProcessor, MovingWall, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "MovingWall", mw_d2q9);
OPENCAL_REGISTER(core::IBoundaryProcessor, MovingWall, core::lattice::D3Q7,
                 (domain::PdfView<core::lattice::D3Q7>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "MovingWall", mw_d3q7);
OPENCAL_REGISTER(core::IBoundaryProcessor, MovingWall, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "MovingWall", mw_d3q19);
OPENCAL_REGISTER(core::IBoundaryProcessor, MovingWall, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "MovingWall", mw_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::wall
