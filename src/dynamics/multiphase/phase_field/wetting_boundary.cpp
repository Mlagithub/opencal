#include <OpenCAL/dynamics/multiphase/phase_field/wetting_boundary.hpp>

namespace opencal::dynamics::phase_field {

namespace core = ::opencal::core;
namespace domain = ::opencal::domain;
using core::real_t;
using core::Index;

template <typename SL>
PhaseFieldWettingSweep<SL>::PhaseFieldWettingSweep(
    opencal::representation::pdf::PdfView<SL>& g_pdfs,
    const opencal::representation::pdf::ScalarView& order_parameter,
    core::span<const core::Index> solid_nodes,
    const domain::FlagField& flag_field,
    core::real_t beta, core::real_t kappa,
    core::real_t phi_A, core::real_t phi_B,
    core::real_t theta_eq)
    : g_pdfs_(g_pdfs)
    , phi_(order_parameter)
    , solid_nodes_(solid_nodes.begin(), solid_nodes.end())
    , flag_field_(&flag_field)
    , beta_(beta), kappa_(kappa)
    , phi_A_(phi_A), phi_B_(phi_B)
    , theta_eq_(theta_eq)
    , nx_(g_pdfs.nx()), ny_(g_pdfs.ny()), nz_(g_pdfs.nz())
    , per_x_(g_pdfs.per_x()), per_y_(g_pdfs.per_y()), per_z_(g_pdfs.per_z())
{}

template <typename SL>
void PhaseFieldWettingSweep<SL>::execute(int current_parity, core::Index /*step*/)
{
    constexpr int Q = SL::Q;
    int next_parity = 1 - current_parity;
    core::real_t xi_val = xi();
    core::real_t cos_theta = std::cos(theta_eq_);

    // 润湿强度: ξ·cos(θ_eq)
    core::real_t wetting_strength = xi_val * cos_theta;

    for (core::Index idx : solid_nodes_) {
        // 当前壁面节点的 φ 值
        core::real_t phi_wall = phi_(idx);

        // 计算润湿梯度: f(φ) = (φ−φ_A)(φ−φ_B)
        core::real_t f_phi = (phi_wall - phi_A_) * (phi_wall - phi_B_);

        for (int q = 0; q < Q; ++q) {
            // 检查邻居是否为 FLUID
            auto opt_neighbor = domain::BlockDomain::neighbor_static<SL>(
                idx, q, nx_, ny_, nz_, per_x_, per_y_, per_z_);

            if (opt_neighbor && flag_field_->get_flag(*opt_neighbor)
                    == ::opencal::core::NodeFlag::FLUID) {
                ::opencal::core::real_t phi_target = phi_wall + wetting_strength * f_phi;
                int opp_q = SL::opp[q];
                const ::opencal::core::real_t g_opp = g_pdfs_.f(idx, opp_q, current_parity);
                g_pdfs_.f(idx, q, next_parity)
                    = -g_opp + ::opencal::core::real_t(2) * SL::w_at(q) * phi_target;
            } else {
                // 邻居非流体 → 标准反弹
                int opp_q = SL::opp[q];
                g_pdfs_.f(idx, q, next_parity) = g_pdfs_.f(idx, opp_q, current_parity);
            }
        }
    }
}

} // namespace opencal::dynamics::phase_field

// Explicit template instantiations — MUST be outside the phase_field namespace
// because lattice headers use opaque namespace references (core::Vector etc.)
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

template class opencal::dynamics::phase_field::PhaseFieldWettingSweep<opencal::core::lattice::D2Q9>;
template class opencal::dynamics::phase_field::PhaseFieldWettingSweep<opencal::core::lattice::D3Q19>;
template class opencal::dynamics::phase_field::PhaseFieldWettingSweep<opencal::core::lattice::D3Q27>;
