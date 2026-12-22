#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <vector>

namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc {

/**
 * @brief 定压出口：零梯度搬运 + 密度校正。
 *
 * 两步：
 *   1. 所有分布取相邻内点的值（开放出口，稳定且不反射）；
 *   2. 给每个方向加上 w_i·(ρ_target − Σf)，把该节点的密度钉到 ρ_target。
 *      校正量按权重各向同性分配，所以不改变动量。
 *
 * 为什么不是反反弹：本工程的 PDF 引擎是 pull 型，内点从不把分布写进边界
 * 节点，边界节点上的反向分布永远是陈旧值，反反弹（-f_ī + 2f^eq）读它就发散；
 * 非平衡外推虽然能跑稳稳态量，但出口法向速度与内点强耦合，实测在出口处
 * 振荡 ±50%。密度校正只约束标量，没有这条反馈路径。
 *
 * 为什么需要它：速度入口 + 零梯度/对流出口是一个没有密度基准的系统，
 * 平均密度会一直往上漂（实测 20000 步涨到 1.43，进出口通量始终差 12%），
 * 定压出口之后密度回到 1，进出口通量的差收敛到几个百分点以内。
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class PressureOutlet final : public DistributionBoundaryCondition {
public:
    PressureOutlet(opencal::representation::pdf::PdfView<Lattice>& pdfs,
                   opencal::representation::pdf::MacroView& macro,
                   const domain::FlagField& flag_field,
                   core::span<const core::Index> indices,
                   core::real_t rho_target,
                   int wall_dir, int wall_axis)
        : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          rho_target_(rho_target), wall_dir_(wall_dir), wall_axis_(wall_axis) {}

    /// Factory constructor (matches IBoundaryCondition registry builder signature)
    PressureOutlet(opencal::representation::pdf::PdfView<Lattice>& pdfs,
                   opencal::representation::pdf::MacroView& macro,
                   const domain::FlagField& flag_field,
                   core::span<const core::Index> indices,
                   const preprocessing::ZoneDescriptor& zd,
                   core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/)
        : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          rho_target_(zd.density > 0 ? zd.density : core::real_t(1)),
          wall_dir_(zd.wall_dir), wall_axis_(zd.wall_axis) {}

    void apply(StepStage stage, core::span<const core::Index> /*nodes*/,
               const core::BoundaryContext& context) override {
        if (stage != StepStage::ApplyBoundary) return;
        const int parity = context.parity;

        const int interior_dir = interior_direction();
        if (interior_dir < 0)
            return;

        for (const core::Index idx : indices_) {
            // 出口面与周期方向相交时，边缘节点要靠回绕才能找到内点邻居。
            auto opt_adj = domain::BlockDomain::neighbor_static<Lattice>(
                idx, interior_dir, pdfs_.nx(), pdfs_.ny(), pdfs_.nz(),
                pdfs_.per_x(), pdfs_.per_y(), pdfs_.per_z());
            if (!opt_adj || flag_field_.get_flag(*opt_adj) != NodeFlag::FLUID)
                continue;

            const core::Index adj = *opt_adj;

            core::real_t rho = 0;
            for (int i = 0; i < Lattice::Q; ++i) {
                const core::real_t f = pdfs_.f(adj, i, parity);
                pdfs_.f(idx, i, parity) = f;
                rho += f;
            }

            const core::real_t correction = rho_target_ - rho;
            for (int i = 0; i < Lattice::Q; ++i)
                pdfs_.f(idx, i, parity) += Lattice::w_at(i) * correction;

            macro_.rho(idx) = rho_target_;
            macro_.template set_velocity<Lattice::D>(
                idx, macro_.template velocity<Lattice::D>(adj));
        }
    }

private:
    /// 边界 -> 内点的单位步方向（在边界轴上）。
    int interior_direction() const {
        for (int d = 0; d < Lattice::Q; ++d) {
            bool along_axis = true;
            for (int k = 0; k < Lattice::D; ++k)
                if (k != wall_axis_ && Lattice::c[d][k] != 0)
                    along_axis = false;
            if (along_axis && Lattice::c[d][wall_axis_] == wall_dir_)
                return d;
        }
        return -1;
    }

    opencal::representation::pdf::PdfView<Lattice>& pdfs_;
    opencal::representation::pdf::MacroView& macro_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> indices_;
    core::real_t rho_target_;
    int wall_dir_;
    int wall_axis_;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_BOUNDARY(PressureOutlet, core::lattice::D2Q9,
                 (opencal::representation::pdf::PdfView<core::lattice::D2Q9>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::PressureOutlet, po_d2q9);
OPENCAL_REGISTER_BOUNDARY(PressureOutlet, core::lattice::D3Q19,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q19>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::PressureOutlet, po_d3q19);
OPENCAL_REGISTER_BOUNDARY(PressureOutlet, core::lattice::D3Q27,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q27>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::PressureOutlet, po_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc
