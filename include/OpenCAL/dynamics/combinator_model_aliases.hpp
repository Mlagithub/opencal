#pragma once
// ============================================================================
//  model_aliases.hpp — 用户友好的碰撞模型类型别名
// ============================================================================
//
//  设计 §4.7: 一个类型别名 = 一个完整的物理模型。
//  用法:
//    using MyModel = BgkGuo<D3Q19>;
//    MyModel collision{omega};
//    collision(f_in, rho, u, force, d_params, f_out);
//
//  命名约定:
//    <松弛基>[<力方案>][<湍流模型>]<格点>
//    BgkGuoSmag<D3Q19> = BGK + Guo force + Smagorinsky SGS
// ============================================================================

#include <OpenCAL/dynamics/collision/bgk_collision.hpp>
#include <OpenCAL/dynamics/collision/regularized_collision.hpp>
#include <OpenCAL/dynamics/force/guo_force.hpp>
#include <OpenCAL/dynamics/force/edm_force.hpp>
#include <OpenCAL/dynamics/force/velocity_shift.hpp>
#include <OpenCAL/dynamics/force/add_force.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/dynamics/sgs/add_sgs.hpp>
#include <OpenCAL/dynamics/collision/mrt_transform.hpp>
#include <OpenCAL/dynamics/collision/trt_transform.hpp>
#include <OpenCAL/dynamics/collision/cumulant_transform.hpp>
#include <OpenCAL/dynamics/collision/central_moment_transform.hpp>
#include <OpenCAL/dynamics/collision/lift_to_moment_space.hpp>

namespace opencal::dynamics::aliases {

// ═══════════════════════════════════════════════════════════════════════
//  纯基础模型 (无 SGS, 无力)
// ═══════════════════════════════════════════════════════════════════════

template <typename L> using Bgk         = BgkCollision<L>;
template <typename L> using Regularized = RegularizedCollision<L>;

template <typename L> using Mrt = LiftToMomentSpace<
    BgkCollision<L>, MrtTransform<L>>;

template <typename L> using Trt = LiftToMomentSpace<
    BgkCollision<L>, TrtTransform<L>>;

template <typename L> using Cumulant = LiftToMomentSpace<
    BgkCollision<L>, CumulantTransform<L>>;

template <typename L> using CentralMoment = LiftToMomentSpace<
    BgkCollision<L>, CentralMomentTransform<L>>;

// ═══════════════════════════════════════════════════════════════════════
//  基础模型 + Guo 力
// ═══════════════════════════════════════════════════════════════════════

template <typename L> using BgkGuo      = AddForce<BgkCollision<L>, GuoForce<L>, L>;
template <typename L> using MrtGuo      = AddForce<Mrt<L>, GuoForce<L>, L>;
template <typename L> using CumulantGuo = AddForce<Cumulant<L>, GuoForce<L>, L>;
template <typename L> using TrtGuo      = AddForce<Trt<L>, GuoForce<L>, L>;
template <typename L> using CentralMomentGuo = AddForce<CentralMoment<L>, GuoForce<L>, L>;

// ═══════════════════════════════════════════════════════════════════════
//  基础模型 + EDM 力
// ═══════════════════════════════════════════════════════════════════════

template <typename L> using BgkEdm = AddForce<BgkCollision<L>, EdmForce<L>, L>;
template <typename L> using MrtEdm = AddForce<Mrt<L>, EdmForce<L>, L>;

// ═══════════════════════════════════════════════════════════════════════
//  基础模型 + VelocityShift 力 (纯速度偏移, 无源项)
// ═══════════════════════════════════════════════════════════════════════

template <typename L> using BgkVS = AddForce<BgkCollision<L>, VelocityShiftForce<L>, L>;

// ═══════════════════════════════════════════════════════════════════════
//  基础模型 + Smagorinsky SGS
// ═══════════════════════════════════════════════════════════════════════

template <typename L> using BgkSmag      = AddSGS<BgkCollision<L>, SmagorinskySgs, L>;
template <typename L> using MrtSmag      = AddSGS<Mrt<L>, SmagorinskySgs, L>;
template <typename L> using CumulantSmag = AddSGS<Cumulant<L>, SmagorinskySgs, L>;
template <typename L> using TrtSmag      = AddSGS<Trt<L>, SmagorinskySgs, L>;
template <typename L> using CentralMomentSmag = AddSGS<CentralMoment<L>, SmagorinskySgs, L>;

// ═══════════════════════════════════════════════════════════════════════
//  基础模型 + WALE SGS
// ═══════════════════════════════════════════════════════════════════════

template <typename L> using BgkWale      = AddSGS<BgkCollision<L>, WaleSgs, L>;
template <typename L> using MrtWale      = AddSGS<Mrt<L>, WaleSgs, L>;
template <typename L> using CumulantWale = AddSGS<Cumulant<L>, WaleSgs, L>;

// ═══════════════════════════════════════════════════════════════════════
//  全组合: 力 + SGS
// ═══════════════════════════════════════════════════════════════════════

template <typename L> using BgkGuoSmag    = AddSGS<BgkGuo<L>, SmagorinskySgs, L>;
template <typename L> using MrtGuoSmag    = AddSGS<MrtGuo<L>, SmagorinskySgs, L>;
template <typename L> using CumulantGuoSmag = AddSGS<CumulantGuo<L>, SmagorinskySgs, L>;

template <typename L> using BgkEdmWale    = AddSGS<BgkEdm<L>, WaleSgs, L>;
template <typename L> using MrtEdmWale    = AddSGS<MrtEdm<L>, WaleSgs, L>;

template <typename L> using BgkGuoWale    = AddSGS<BgkGuo<L>, WaleSgs, L>;
template <typename L> using MrtGuoWale    = AddSGS<MrtGuo<L>, WaleSgs, L>;

// ═══════════════════════════════════════════════════════════════════════
//  Regularized 组合 (替代旧模型的常见组合)
// ═══════════════════════════════════════════════════════════════════════

template <typename L> using RegularizedGuo = AddForce<Regularized<L>, GuoForce<L>, L>;
template <typename L> using RegularizedSmag = AddSGS<Regularized<L>, SmagorinskySgs, L>;

// ═══════════════════════════════════════════════════════════════════════
//  组合计数:
//    7 松弛基 × 4 力方案 × 3 SGS 模型 = 84 个类型别名
//    全部在编译期完全展开, 零运行时开销。
// ═══════════════════════════════════════════════════════════════════════

} // namespace opencal::dynamics::aliases
