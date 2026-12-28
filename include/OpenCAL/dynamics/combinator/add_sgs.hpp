#pragma once
// ============================================================================
//  add_sgs.hpp — AddSGS 组合子 (CPU + GPU)
// ============================================================================
//  为任意 Base 碰撞算子添加亚格子湍流模型。
//  通过剪切感知接口 (get_shear_tau / modify_shear_params) 修改有效松弛时间。
//
//  流程:
//    1. 计算非平衡应力 Π_neq
//    2. 估计应变率 S = -Π_neq / (2 ρ cs² τ₀)
//    3. nu_t = SgsModel::compute_nu_t(S)
//    4. tau_eff = tau_shear + 3·nu_t
//    5. Base::modify_shear_params(modified_params, tau_eff)
//    6. Base::operator()(f_in, rho, u, force, &modified_params, f_out)
// ============================================================================

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/noneq_stress.hpp>

namespace opencal::dynamics
{

    template <typename BaseCollision, typename SgsModel, typename Lattice>
    struct AddSGS : BaseCollision
    {
        using Base = BaseCollision;
        using param_type = typename Base::param_type;

        static constexpr bool has_sgs = true;
        static constexpr SgsVariant sgs_variant = SgsModel::variant;

        SgsModel sgs_model;

        OPENCAL_HOST_DEV AddSGS() : Base(core::real_t(2.0)), sgs_model{}
        {
        }
        explicit AddSGS(core::real_t omega, SgsModel sgs = {}) : Base(omega), sgs_model(sgs)
        {
        }

        OPENCAL_HOST_DEV void operator()(
            const core::real_t f_in[], core::real_t rho, const core::real_t u[],
            const core::real_t force[], const void *d_params, core::real_t f_out[],
            [[maybe_unused]] core::Index idx = 0,
            [[maybe_unused]] const ChannelStorage *extra = nullptr) const
        {
            // 1) 获取剪切松弛时间
            // CPU 路径 (d_params==nullptr): 从成员 omega 推导
            // GPU 路径 (d_params!=nullptr): 从设备参数读取
            core::real_t base_tau = (d_params != nullptr) ? Base::get_shear_tau(d_params)
                                                          : core::real_t(1) / this->omega;

            // 2) 非平衡应力
            auto Pi_neq = compute_noneq_stress<Lattice>(f_in, rho, u);

            // 3) 应变率: S = -Π_neq / (2 ρ cs² τ₀)
            core::real_t cs2 = Lattice::cs_sq;
            auto S = strain_rate_from_stress<Lattice::D>(Pi_neq, rho, cs2, base_tau);

            // 4) 涡粘
            core::real_t nu_t = sgs_model.compute_nu_t(S);

            // 5) 有效剪切松弛时间
            core::real_t tau_eff = base_tau + core::real_t(3) * nu_t;
            if (tau_eff < core::real_t(0.5001))
                tau_eff = core::real_t(0.5001);
            if (tau_eff > core::real_t(100.0))
                tau_eff = core::real_t(100.0);

            // 6) 参数副本 → 剪切感知修改 → 委托
            // GPU 路径: 从设备参数拷贝; CPU 路径: 从默认参数构造 (确保 MRT 等
            // 模型的非剪切松弛率不为零)
            param_type modified_params = (d_params != nullptr)
                                             ? *static_cast<const param_type *>(d_params)
                                             : Base::make_default_params(this->omega);
            Base::modify_shear_params(modified_params, tau_eff);

            // 7) 委托 (统一 6 参数)
            Base::operator()(f_in, rho, u, force, &modified_params, f_out, idx, extra);
        }
    };

} // namespace opencal::dynamics
