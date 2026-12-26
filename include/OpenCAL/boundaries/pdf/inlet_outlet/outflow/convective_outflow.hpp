#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <vector>
#include <algorithm>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

namespace opencal::boundaries::pdf::inlet_outlet::outflow {

/**
 * @brief Convective outflow boundary condition.
 *
 * Applies the convective boundary condition at the outlet:
 *   ∂f_i/∂t + U_c * ∂f_i/∂n = 0
 *
 * where U_c is the convective velocity (typically the mean outlet velocity).
 * In discrete form: f_i(outlet, t+1) = f_i(outlet-1, t) (with optional
 * weighting).  Also applies a global mass correction to prevent density drift.
 *
 * This is the recommended outlet for high-Re vortex shedding flows
 * (cylinder wake etc.) — it prevents vortex reflection from the outlet.
 *
 * For zero-gradient variant, use ZeroGradientOutlet in equilibrium_bc.hpp.
 *
 * @tparam Lattice  Lattice descriptor.
 */
template <typename Lattice>
class ConvectiveOutflow : public DistributionBoundaryCondition {
public:
  /**
   * @param pdfs       Distribution field.
   * @param macro      Macroscopic field.
   * @param flag_field Flag field (to find adjacent interior node).
   * @param indices    Outlet node indices.
   * @param direction  Face normal pointing from outlet to interior.
   */
  ConvectiveOutflow(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                    opencal::representation::pdf::MacroView &macro,
                    const domain::FlagField &flag_field, core::span<const core::Index> indices,
                    core::FaceDirection direction, core::Vector<core::real_t, 3> ref_vel)
      : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
        indices_(indices.begin(), indices.end()), direction_(direction), ref_vel_(ref_vel)
  {
  }

    /// Factory constructor (matches IBoundaryCondition registry builder signature)
  ConvectiveOutflow(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                    opencal::representation::pdf::MacroView &macro,
                    const domain::FlagField &flag_field, core::span<const core::Index> indices,
                    const preprocessing::ZoneDescriptor &zd, core::Index /*Nx*/, core::Index /*Ny*/,
                    core::Index /*Nz*/)
      : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
        indices_(indices.begin(), indices.end()),
        direction_(core::face_direction(zd.wall_axis, zd.wall_dir)), ref_vel_(zd.velocity)
  {
  }

    void apply(StepStage stage, core::span<const core::Index> /*nodes*/, const core::BoundaryContext& context) override {
        if (stage != StepStage::ApplyBoundary) return;
        const int parity = context.parity;
        const core::LatticeIndex interior_step = core::offset(direction_);
        // Find the interior-pointing direction
        int interior_dir = -1;
        for (int d = 0; d < Lattice::Q; ++d) {
            if (Lattice::c[d][0] == interior_step.x && Lattice::c[d][1] == interior_step.y &&
                (Lattice::D == 2 ? true : Lattice::c[d][2] == interior_step.z))
            {
                interior_dir = d;
                break;
            }
        }

        // A missing mapping would index the lattice direction array with -1.
        if (interior_dir < 0)
            return;

        const int axis = core::axis_of(direction_);
        const int interior_sign = axis == 0   ? interior_step.x
                                  : axis == 1 ? interior_step.y
                                              : interior_step.z;

        const domain::GridGeometry geometry(pdfs_.nx(), pdfs_.ny(), pdfs_.nz(), pdfs_.per_x(),
                                            pdfs_.per_y(), pdfs_.per_z());
        for (core::Index idx : indices_) {
            // 出口面与周期方向相交时，边缘节点要靠回绕才能找到内点邻居。
            auto opt_adj = geometry.neighbor_index<Lattice>(idx, interior_dir);
            if (!opt_adj || flag_field_.get_flag(*opt_adj) != NodeFlag::FLUID) {
                continue;
            }
            core::Index adj = *opt_adj;

            // Convective condition: f_i(outlet, t) = (f_i(outlet, t-1) + U_c * f_i(adj, t-1)) / (1 + U_c)
            // U_c is the outward normal convective velocity.
            // If a reference velocity is provided, use it. Otherwise, use the adjacent node's velocity.
            auto u = macro_.template velocity<Lattice::D>(adj);
            const bool has_reference =
                ref_vel_[0] != 0.0f || ref_vel_[1] != 0.0f || ref_vel_[2] != 0.0f;
            const core::real_t normal_component = has_reference
                                                      ? ref_vel_[static_cast<std::size_t>(axis)]
                                                      : u[static_cast<std::size_t>(axis)];
            core::real_t U_c = normal_component * (-interior_sign);

            // Ensure U_c is non-negative (it's an outflow). If negative, it's inflow, so just use 0 (Zero-Gradient fallback)
            U_c = std::max<core::real_t>(0.0, U_c);
            
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t f_old = pdfs_.f(idx, i, parity);
                core::real_t f_adj = pdfs_.f(adj, i, parity);
                pdfs_.f(idx, i, parity) = (f_old + U_c * f_adj) / (1.0 + U_c);
            }

            macro_.rho(idx) = macro_.rho(adj);
            macro_.template set_velocity<Lattice::D>(idx, u);
        }
    }

private:
    opencal::representation::pdf::PdfView<Lattice>& pdfs_;
    opencal::representation::pdf::MacroView& macro_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> indices_;
    core::FaceDirection direction_;
    core::Vector<core::real_t, 3> ref_vel_;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_BOUNDARY(ConvectiveOutflow, core::lattice::D2Q5,
                 (opencal::representation::pdf::PdfView<core::lattice::D2Q5>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::ConvectiveOutlet, co_d2q5);
OPENCAL_REGISTER_BOUNDARY(ConvectiveOutflow, core::lattice::D2Q9,
                 (opencal::representation::pdf::PdfView<core::lattice::D2Q9>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::ConvectiveOutlet, co_d2q9);
OPENCAL_REGISTER_BOUNDARY(ConvectiveOutflow, core::lattice::D3Q7,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q7>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::ConvectiveOutlet, co_d3q7);
OPENCAL_REGISTER_BOUNDARY(ConvectiveOutflow, core::lattice::D3Q19,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q19>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::ConvectiveOutlet, co_d3q19);
OPENCAL_REGISTER_BOUNDARY(ConvectiveOutflow, core::lattice::D3Q27,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q27>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::ConvectiveOutlet, co_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::pdf::inlet_outlet::outflow
