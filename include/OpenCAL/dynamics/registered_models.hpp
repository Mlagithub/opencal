#pragma once
// ============================================================================
//  registered_models.hpp — 组合子模型自注册
// ============================================================================

#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/lattice_defs.hpp>

#include <OpenCAL/dynamics/collision/bgk_collision.hpp>
#include <OpenCAL/dynamics/collision/regularized_collision.hpp>
#include <OpenCAL/dynamics/transform/cumulant_transform.hpp>
#include <OpenCAL/dynamics/transform/central_moment_transform.hpp>
#include <OpenCAL/dynamics/force/guo_force.hpp>
#include <OpenCAL/dynamics/force/edm_force.hpp>
#include <OpenCAL/dynamics/combinator/add_force.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/dynamics/combinator/add_sgs.hpp>
#include <OpenCAL/dynamics/transform/mrt_transform.hpp>
#include <OpenCAL/dynamics/transform/trt_transform.hpp>
#include <OpenCAL/dynamics/combinator/lift_to_moment_space.hpp>
#include <OpenCAL/dynamics/composed_dynamics.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/zcs_bgk_collision.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/zcs_force.hpp>
#include <OpenCAL/dynamics/transform/phase_mrt_transform.hpp>
namespace opencal::dynamics {

// ── 类型别名 (OPENCAL_REGISTER 宏需要单模板参数) ────────────────────

template <typename Lattice>
using BgkComposed = ComposedDynamics<Lattice, BgkCollision<Lattice>>;

template <typename Lattice>
using BgkGuoComposed = ComposedDynamics<Lattice,
    AddForce<BgkCollision<Lattice>, GuoForce<Lattice>, Lattice>>;

template <typename Lattice>
using BgkSmagComposed = ComposedDynamics<Lattice,
    AddSGS<BgkCollision<Lattice>, SmagorinskySgs, Lattice>>;

template <typename Lattice>
using BgkGuoSmagComposed = ComposedDynamics<Lattice,
    AddSGS<AddForce<BgkCollision<Lattice>, GuoForce<Lattice>, Lattice>,
           SmagorinskySgs, Lattice>>;

template <typename Lattice>
using MrtComposed = ComposedDynamics<Lattice,
    LiftToMomentSpace<BgkCollision<Lattice>, MrtTransform<Lattice>>>;

template <typename Lattice>
using TrtComposed = ComposedDynamics<Lattice,
    LiftToMomentSpace<BgkCollision<Lattice>, TrtTransform<Lattice>>>;

// ── EDM 力方案组合 ─────────────────────────────────────────────────
template <typename Lattice>
using BgkEdmComposed = ComposedDynamics<Lattice,
    AddForce<BgkCollision<Lattice>, EdmForce<Lattice>, Lattice>>;

template <typename Lattice>
using MrtEdmComposed = ComposedDynamics<Lattice,
    AddForce<LiftToMomentSpace<BgkCollision<Lattice>, MrtTransform<Lattice>>,
             EdmForce<Lattice>, Lattice>>;

// ── WALE SGS 组合 ─────────────────────────────────────────────────
template <typename Lattice>
using BgkWaleComposed = ComposedDynamics<Lattice,
    AddSGS<BgkCollision<Lattice>, WaleSgs, Lattice>>;

template <typename Lattice>
using MrtWaleComposed = ComposedDynamics<Lattice,
    AddSGS<LiftToMomentSpace<BgkCollision<Lattice>, MrtTransform<Lattice>>,
           WaleSgs, Lattice>>;

// ── 叶节点 (非 Transform) ──────────────────────────────────────────────
template <typename Lattice>
using RegularizedComposed = ComposedDynamics<Lattice, RegularizedCollision<Lattice>>;

template <typename Lattice>
using CumulantComposed = ComposedDynamics<Lattice,
    LiftToMomentSpace<BgkCollision<Lattice>, CumulantTransform<Lattice>>>;

template <typename Lattice>
using CentralMomentComposed = ComposedDynamics<Lattice,
    LiftToMomentSpace<BgkCollision<Lattice>, CentralMomentTransform<Lattice>>>;

// NOLINTBEGIN(cert-err58-cpp)

// ═══════════════════════════════════════════════════════════════════════
//  编译期概念验证 — 确保所有注册类型满足 CollisionOp / ShearAware
// ═══════════════════════════════════════════════════════════════════════
static_assert(is_collision_op_v<BgkCollision<core::lattice::D2Q9>, core::lattice::D2Q9>);
static_assert(is_collision_op_v<BgkCollision<core::lattice::D3Q19>, core::lattice::D3Q19>);
static_assert(is_shear_aware_collision_op_v<BgkCollision<core::lattice::D2Q9>, core::lattice::D2Q9>);
static_assert(is_shear_aware_collision_op_v<BgkCollision<core::lattice::D3Q19>, core::lattice::D3Q19>);

// ═══════════════════════════════════════════════════════════════════════
//  旧名称 — 重定向到组合子实现 (替换旧的 *Dynamics 类)
// ═══════════════════════════════════════════════════════════════════════

// ── "BGK" → BgkGuoComposed ────────────────────────────────────────────
// "BGK" = BgkCollision + GuoForce — 向后兼容旧 BgkDynamics 内联力处理
OPENCAL_REGISTER(core::IDynamics, BgkGuoComposed, core::lattice::D2Q5,
                 (domain::PdfView<core::lattice::D2Q5> &, domain::MacroView &,
                  core::real_t), "BGK", cb_d2q5);
OPENCAL_REGISTER(core::IDynamics, BgkGuoComposed, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9> &, domain::MacroView &,
                  core::real_t), "BGK", cb_d2q9);
OPENCAL_REGISTER(core::IDynamics, BgkGuoComposed, core::lattice::D3Q7,
                 (domain::PdfView<core::lattice::D3Q7> &, domain::MacroView &,
                  core::real_t), "BGK", cb_d3q7);
OPENCAL_REGISTER(core::IDynamics, BgkGuoComposed, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19> &, domain::MacroView &,
                  core::real_t), "BGK", cb_d3q19);
OPENCAL_REGISTER(core::IDynamics, BgkGuoComposed, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27> &, domain::MacroView &,
                  core::real_t), "BGK", cb_d3q27);

// ── "MRT" → MrtComposed ──────────────────────────────────────────────
OPENCAL_REGISTER(core::IDynamics, MrtComposed, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9> &, domain::MacroView &,
                  core::real_t), "MRT", mrt_composed_d2q9);
OPENCAL_REGISTER(core::IDynamics, MrtComposed, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19> &, domain::MacroView &,
                  core::real_t), "MRT", mrt_composed_d3q19);
OPENCAL_REGISTER(core::IDynamics, MrtComposed, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27> &, domain::MacroView &,
                  core::real_t), "MRT", mrt_composed_d3q27);

// ── "TRT" → TrtComposed ──────────────────────────────────────────────
OPENCAL_REGISTER(core::IDynamics, TrtComposed, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9> &, domain::MacroView &,
                  core::real_t), "TRT", trt_composed_d2q9);
OPENCAL_REGISTER(core::IDynamics, TrtComposed, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19> &, domain::MacroView &,
                  core::real_t), "TRT", trt_composed_d3q19);
OPENCAL_REGISTER(core::IDynamics, TrtComposed, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27> &, domain::MacroView &,
                  core::real_t), "TRT", trt_composed_d3q27);

// ── "Regularized" → RegularizedComposed ──────────────────────────────
OPENCAL_REGISTER(core::IDynamics, RegularizedComposed, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9> &, domain::MacroView &,
                  core::real_t), "Regularized", reg_composed_d2q9);
OPENCAL_REGISTER(core::IDynamics, RegularizedComposed, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19> &, domain::MacroView &,
                  core::real_t), "Regularized", reg_composed_d3q19);
OPENCAL_REGISTER(core::IDynamics, RegularizedComposed, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27> &, domain::MacroView &,
                  core::real_t), "Regularized", reg_composed_d3q27);

// ── "Cumulant" → CumulantComposed ────────────────────────────────────
OPENCAL_REGISTER(core::IDynamics, CumulantComposed, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9> &, domain::MacroView &,
                  core::real_t), "Cumulant", cumulant_composed_d2q9);
OPENCAL_REGISTER(core::IDynamics, CumulantComposed, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19> &, domain::MacroView &,
                  core::real_t), "Cumulant", cumulant_composed_d3q19);
OPENCAL_REGISTER(core::IDynamics, CumulantComposed, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27> &, domain::MacroView &,
                  core::real_t), "Cumulant", cumulant_composed_d3q27);

// ── "CentralMoment" → CentralMomentComposed ──────────────────────────
OPENCAL_REGISTER(core::IDynamics, CentralMomentComposed, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9> &, domain::MacroView &,
                  core::real_t), "CentralMoment", cm_composed_d2q9);
OPENCAL_REGISTER(core::IDynamics, CentralMomentComposed, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19> &, domain::MacroView &,
                  core::real_t), "CentralMoment", cm_composed_d3q19);
OPENCAL_REGISTER(core::IDynamics, CentralMomentComposed, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27> &, domain::MacroView &,
                  core::real_t), "CentralMoment", cm_composed_d3q27);

// ── "Smagorinsky" → BgkSmagComposed ──────────────────────────────────
OPENCAL_REGISTER(core::IDynamics, BgkSmagComposed, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9> &, domain::MacroView &,
                  core::real_t), "Smagorinsky", smag_composed_d2q9);
OPENCAL_REGISTER(core::IDynamics, BgkSmagComposed, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19> &, domain::MacroView &,
                  core::real_t), "Smagorinsky", smag_composed_d3q19);

// ── "Wale" → BgkWaleComposed ─────────────────────────────────────────
OPENCAL_REGISTER(core::IDynamics, BgkWaleComposed, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9> &, domain::MacroView &,
                  core::real_t), "Wale", wale_composed_d2q9);
OPENCAL_REGISTER(core::IDynamics, BgkWaleComposed, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19> &, domain::MacroView &,
                  core::real_t), "Wale", wale_composed_d3q19);

// ═══════════════════════════════════════════════════════════════════════
//  ZCS consistent-conservative fluid (Phase 3)
// ═══════════════════════════════════════════════════════════════════════

template <typename Lattice>
using ZcsBgkGuoComposed = ComposedDynamics<Lattice,
    AddForce<ZcsBgkCollision<Lattice>, ZcsForce<Lattice>, Lattice>>;

OPENCAL_REGISTER(core::IDynamics, ZcsBgkGuoComposed, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9> &, domain::MacroView &,
                  core::real_t), "ZCS_Guo", zcs_bgk_guo_d2q9);
OPENCAL_REGISTER(core::IDynamics, ZcsBgkGuoComposed, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19> &, domain::MacroView &,
                  core::real_t), "ZCS_Guo", zcs_bgk_guo_d3q19);

// ═══════════════════════════════════════════════════════════════════════
//  PhaseMRT — phase-field MRT (Zhan-Chai-Shi 2022) collision
// ═══════════════════════════════════════════════════════════════════════

template <typename Lattice>
using PhaseMrtComposed = ComposedDynamics<Lattice,
    LiftToMomentSpace<BgkCollision<Lattice>, PhaseMrtTransform<Lattice>>>;

OPENCAL_REGISTER(core::IDynamics, PhaseMrtComposed, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9> &, domain::MacroView &,
                  core::real_t), "PhaseMRT", phase_mrt_d2q9);

// ═══════════════════════════════════════════════════════════════════════
//  多相流模型示例 (需显式 include multiphase/ 头文件)
// ═══════════════════════════════════════════════════════════════════════
//
//  启用方式: 在编译前取消下方注释, 并确保已 include:
//    #include <OpenCAL/dynamics/multiphase/shan_chen_interaction.hpp>
//    #include <OpenCAL/dynamics/multiphase/free_energy_interaction.hpp>
//    #include <OpenCAL/dynamics/multiphase/shan_chen/eos.hpp>
//
//  // Shan-Chen + BGK + Guo 力
//  template <typename Lattice, typename EOS>
//  using ShanChenBgkGuo = ComposedDynamics<Lattice,
//      AddForce<BgkCollision<Lattice>, GuoForce<Lattice>, Lattice>,
//      ShanChenInteraction<Lattice, EOS>>;
//
//  // FreeEnergy + BGK + Guo 力
//  template <typename Lattice>
//  using FreeEnergyBgkGuo = ComposedDynamics<Lattice,
//      AddForce<BgkCollision<Lattice>, GuoForce<Lattice>, Lattice>,
//      FreeEnergyInteraction<Lattice>>;

// NOLINTEND(cert-err58-cpp)

// ZCS & PhaseMRT leaf nodes: verify CollisionOp contract
static_assert(is_collision_op_v<ZcsBgkCollision<core::lattice::D2Q9>, core::lattice::D2Q9>, "ZCS leaf must satisfy CollisionOp");
static_assert(is_collision_op_v<BgkCollision<core::lattice::D2Q9>, core::lattice::D2Q9>, "BGK leaf must satisfy CollisionOp (PhaseMRT base)");

// compute_and_write_macro unified: every CollisionOp inherits DefaultMacroCompute,
// every ComposedDynamics always forwards. No has_custom_macro_compute SFINAE needed.
// Verified by kernel instantiation, not static_assert.

} // namespace opencal::dynamics

