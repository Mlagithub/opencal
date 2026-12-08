#pragma once
// ============================================================================
//  wetting_boundary.hpp — 相场润湿边界条件 (后碰撞扫掠)
// ============================================================================
//
//  实现 Zhan, Chai, Shi (2022) 的相场润湿边界条件:
//
//    ∂φ/∂n = − ξ · (φ − φ_A)(φ − φ_B)
//
//    其中 ξ = √(2β/κ) · cos(θ_eq)  (接触角参数)
//
//  对每个固体壁面节点:
//    1. 遍历所有方向, 找到邻居是 FLUID 的方向
//    2. 计算 φ_target = φ_wall + ξ·(φ_wall−φ_A)(φ_wall−φ_B) · (法向符号)
//    3. 用反反弹格式设置未知入射分布:
//       g_i(wall, next_parity) = −g_opp(i)(wall, current_parity)
//                              + 2·w_i·φ_target
//    4. 邻居是固体的方向: 标准反弹 (g_i(wall) = g_opp(i)(wall))
//
//  注册为 scheduler 后碰撞扫掠 (Phase C)。
//  参考: MaterialTemperatureWallSweep (thermal_convection.hpp)。
// ============================================================================

#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <vector>
#include <cmath>

namespace opencal::dynamics::phase_field {

using core::real_t;
using core::Index;

/// Cold-path parameters a model declares for PhaseFieldWetting.
struct PhaseFieldWettingParams {
    real_t beta = 1;
    real_t kappa = 0.01;
    real_t phi_A = -1;
    real_t phi_B = 1;
    real_t theta_rad = 1.5707963267948966;
};

template <typename SL>  // SL = 序参数分布格子 (D2Q5 / D3Q7)
class PhaseFieldWettingSweep : public core::ISweep {
public:
    /// @param g_pdfs         序参数分布 PDF 场 (读写)
    /// @param order_parameter φ ScalarView (读当前 φ 值)
    /// @param solid_nodes    固体节点列表
    /// @param flag_field     节点标志场 (区分 FLUID / SOLID)
    /// @param beta, kappa    自由能参数
    /// @param phi_A, phi_B   序参数平衡值
    /// @param theta_eq       平衡接触角 (弧度)
    PhaseFieldWettingSweep(
        opencal::representation::pdf::PdfView<SL>& g_pdfs,
        const opencal::representation::pdf::ScalarView& order_parameter,
        core::span<const core::Index> solid_nodes,
        const domain::FlagField& flag_field,
        core::real_t beta, core::real_t kappa,
        core::real_t phi_A, core::real_t phi_B,
        core::real_t theta_eq);

    void execute(int current_parity, core::Index step) override;

    void set_contact_angle(core::real_t theta_rad) { theta_eq_ = theta_rad; }

private:
    opencal::representation::pdf::PdfView<SL>& g_pdfs_;
    const opencal::representation::pdf::ScalarView& phi_;
    std::vector<core::Index> solid_nodes_;
    const domain::FlagField* flag_field_;
    core::real_t beta_, kappa_;
    core::real_t phi_A_, phi_B_;
    core::real_t theta_eq_;  // 弧度

    // Grid dimensions
    core::Index nx_, ny_, nz_;
    bool per_x_, per_y_, per_z_;

    /// 计算润湿参数 ξ = √(2β/κ)
    core::real_t xi() const {
        return std::sqrt(core::real_t(2) * beta_ / kappa_);
    }
};

} // namespace opencal::dynamics::phase_field
