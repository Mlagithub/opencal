#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/boundaries/zone_boundary.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <vector>
#include <cmath>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

namespace opencal::boundaries::pdf::inlet_outlet::velocity_inlet {

/**
 * @brief Non-Equilibrium Extrapolation (NEE) velocity inlet boundary.
 *
 * Reconstructs unknown populations at the inlet as:
 *   f_i = f_i^eq(ρ_adj, u_target) + (f_i^neq)_adj
 *
 * where (f_i^neq)_adj is the non-equilibrium part from the adjacent
 * interior fluid node.  This is more accurate and stable than simple
 * equilibrium assignment.
 *
 * Reference: Zhao-Li Guo et al. (2002), "Non-equilibrium extrapolation
 * method for velocity and pressure boundary conditions in the lattice
 * Boltzmann method", Chinese Physics, 11(4):366.
 *
 * @tparam Lattice  Lattice descriptor.
 */
template <typename Lattice>
class NeeVelocityInlet : public DistributionBoundaryCondition {
public:
    /**
     * @param pdfs       Distribution field.
     * @param macro      Macroscopic field.
     * @param flag_field Flag field (to find adjacent fluid nodes).
     * @param indices    Inlet node indices.
     * @param u_target   Target velocity (lattice units).
     * @param Nx,Ny,Nz   Grid dimensions.
     * @param wall_dir   Direction from inlet to interior (+1 or -1 along an axis).
     * @param wall_axis  Axis of the inlet face: 0=x, 1=y, 2=z.
     */
    NeeVelocityInlet(opencal::representation::pdf::PdfView<Lattice>& pdfs,
                     opencal::representation::pdf::MacroView& macro,
                     const domain::FlagField& flag_field,
                     core::span<const core::Index> indices,
                     const core::Vector<core::real_t, Lattice::D>& u_target,
                     int wall_dir, int wall_axis)
        : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          u_target_(u_target),
          wall_dir_(wall_dir), wall_axis_(wall_axis)
    {}

    /// Factory constructor (matches IBoundaryCondition registry builder signature)
    NeeVelocityInlet(opencal::representation::pdf::PdfView<Lattice>& pdfs,
                     opencal::representation::pdf::MacroView& macro,
                     const domain::FlagField& flag_field,
                     core::span<const core::Index> indices,
                     const preprocessing::ZoneDescriptor& zd,
                     core::Index Nx, core::Index Ny, core::Index Nz)
        : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          u_target_{},
          wall_dir_(zd.wall_dir), wall_axis_(zd.wall_axis),
          ramp_steps_(zd.profile.ramp_steps)
    {
        for (int d = 0; d < Lattice::D && d < 3; ++d)
            u_target_[d] = static_cast<core::real_t>(zd.velocity[d]);

        // 剖面在构造期展开成逐节点速度：入口节点集合在编译后不再变化，
        // 每步重算剖面只会给内层循环多加一次查表。
        const auto factors = opencal::boundaries::inlet_profile_factors(
            zd.profile, indices, Nx, Ny, Nz, Lattice::D);
        if (!factors.empty()) {
            node_u_.resize(indices_.size(), u_target_);
            for (std::size_t i = 0; i < indices_.size(); ++i)
                for (int d = 0; d < Lattice::D; ++d)
                    node_u_[i][d] = u_target_[d] * factors[i];
        }
    }

    void apply(StepStage stage, core::span<const core::Index> /*nodes*/, const core::BoundaryContext& context) override {
        if (stage != StepStage::ApplyBoundary) return;
        const int parity = context.parity;
        const core::real_t ramp = ramped_fraction(static_cast<core::Index>(context.step));
        // Precompute the "gather" direction to reach the adjacent interior node.
        // From the inlet node, the interior is one step in wall_dir along wall_axis.
        int interior_dir = -1;
        for (int d = 0; d < Lattice::Q; ++d) {
            if constexpr (Lattice::D == 2) {
                if (wall_axis_ == 0 && Lattice::c[d][0] == wall_dir_ && Lattice::c[d][1] == 0)
                    { interior_dir = d; break; }
                if (wall_axis_ == 1 && Lattice::c[d][1] == wall_dir_ && Lattice::c[d][0] == 0)
                    { interior_dir = d; break; }
            } else {
                if (wall_axis_ == 0 && Lattice::c[d][0] == wall_dir_
                    && Lattice::c[d][1] == 0 && Lattice::c[d][2] == 0)
                    { interior_dir = d; break; }
                if (wall_axis_ == 1 && Lattice::c[d][1] == wall_dir_
                    && Lattice::c[d][0] == 0 && Lattice::c[d][2] == 0)
                    { interior_dir = d; break; }
                if (wall_axis_ == 2 && Lattice::c[d][2] == wall_dir_
                    && Lattice::c[d][0] == 0 && Lattice::c[d][1] == 0)
                    { interior_dir = d; break; }
            }
        }

        // A missing mapping would index the lattice direction array with -1.
        if (interior_dir < 0)
            return;

        for (std::size_t k = 0; k < indices_.size(); ++k) {
            const core::Index idx = indices_[k];
            const auto& u_node =
                node_u_.empty() ? scaled(u_target_, ramp)
                                : scaled(node_u_[k], ramp);
            // Find adjacent interior fluid node
            // 入口面与周期方向相交时，边缘节点要靠回绕才能找到内点邻居。
            auto opt_adj = domain::BlockDomain::neighbor_static<Lattice>(
                idx, interior_dir, pdfs_.nx(), pdfs_.ny(), pdfs_.nz(),
                pdfs_.per_x(), pdfs_.per_y(), pdfs_.per_z());
            if (!opt_adj) continue;

            core::Index adj = *opt_adj;
            if (flag_field_.get_flag(adj) != NodeFlag::FLUID) continue;

            // Read density from adjacent node (velocity is enforced)
            core::real_t rho_adj = macro_.rho(adj);
            core::real_t rho = rho_adj;

            // NEE: f_i(inlet) = f_i^eq(rho, u_target) + (f_i(adj) - f_i^eq(adj))
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t feq_boundary = dynamics::compute_feq<Lattice>(i, rho, u_node);

                auto u_adj = macro_.template velocity<Lattice::D>(adj);
                core::real_t feq_adj = dynamics::compute_feq<Lattice>(i, rho_adj, u_adj);
                core::real_t f_adj = pdfs_.f(adj, i, parity);
                core::real_t f_neq = f_adj - feq_adj;

                pdfs_.f(idx, i, parity) = feq_boundary + f_neq;
            }

            // Store macroscopic state at the inlet
            macro_.rho(idx) = rho;
            macro_.template set_velocity<Lattice::D>(idx, u_node);
        }
    }

private:
    /// 目标速度按斜坡缩放；无斜坡时 ramp == 1，结果等于原值。
    static core::Vector<core::real_t, Lattice::D>
    scaled(const core::Vector<core::real_t, Lattice::D>& u, core::real_t ramp) {
        core::Vector<core::real_t, Lattice::D> out = u;
        for (int d = 0; d < Lattice::D; ++d)
            out[d] = u[d] * ramp;
        return out;
    }

    /// 余弦斜坡：两端一阶导为零，所以阶跃不再激起进出口之间的声学驻波。
    core::real_t ramped_fraction(core::Index step) const {
        if (ramp_steps_ <= 0)
            return 1;
        if (step >= static_cast<core::Index>(ramp_steps_))
            return 1;
        const auto s = static_cast<core::real_t>(step) /
                       static_cast<core::real_t>(ramp_steps_);
        return core::real_t(0.5) *
               (core::real_t(1) - std::cos(core::real_t(3.14159265358979323846) * s));
    }

    opencal::representation::pdf::PdfView<Lattice>& pdfs_;
    opencal::representation::pdf::MacroView& macro_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> indices_;
    core::Vector<core::real_t, Lattice::D> u_target_;
    /// 剖面入口的逐节点速度，与 indices_ 同序；空表示均匀入口。
    std::vector<core::Vector<core::real_t, Lattice::D>> node_u_;
    int wall_dir_;
    int wall_axis_;
    /// 0 表示入口速度不爬升，第一步就是目标速度。
    int ramp_steps_ = 0;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_BOUNDARY(NeeVelocityInlet, core::lattice::D2Q5,
                 (opencal::representation::pdf::PdfView<core::lattice::D2Q5>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::VelocityInlet, vi_d2q5);
OPENCAL_REGISTER_BOUNDARY(NeeVelocityInlet, core::lattice::D2Q5,
                 (opencal::representation::pdf::PdfView<core::lattice::D2Q5>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::NeeVelocityInlet, vine_d2q5);
OPENCAL_REGISTER_BOUNDARY(NeeVelocityInlet, core::lattice::D2Q9,
                 (opencal::representation::pdf::PdfView<core::lattice::D2Q9>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::VelocityInlet, vi_d2q9);
OPENCAL_REGISTER_BOUNDARY(NeeVelocityInlet, core::lattice::D2Q9,
                 (opencal::representation::pdf::PdfView<core::lattice::D2Q9>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::NeeVelocityInlet, vine_d2q9);
OPENCAL_REGISTER_BOUNDARY(NeeVelocityInlet, core::lattice::D3Q7,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q7>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::VelocityInlet, vi_d3q7);
OPENCAL_REGISTER_BOUNDARY(NeeVelocityInlet, core::lattice::D3Q7,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q7>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::NeeVelocityInlet, vine_d3q7);
OPENCAL_REGISTER_BOUNDARY(NeeVelocityInlet, core::lattice::D3Q19,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q19>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::VelocityInlet, vi_d3q19);
OPENCAL_REGISTER_BOUNDARY(NeeVelocityInlet, core::lattice::D3Q19,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q19>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::NeeVelocityInlet, vine_d3q19);
OPENCAL_REGISTER_BOUNDARY(NeeVelocityInlet, core::lattice::D3Q27,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q27>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::VelocityInlet, vi_d3q27);
OPENCAL_REGISTER_BOUNDARY(NeeVelocityInlet, core::lattice::D3Q27,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q27>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::NeeVelocityInlet, vine_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::pdf::inlet_outlet::velocity_inlet
