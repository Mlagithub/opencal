#pragma once
// ============================================================================
//  concepts.hpp — CollisionOp 和 ShearAwareCollisionOp 概念定义
// ============================================================================
//  使用 static_assert + SFINAE 实现 (兼容 C++17 / CUDA 11.x),
//  C++20 concepts 语法仅在注释中给出, 待 nvcc 12 普及后迁移。
//
//  CollisionOp:     所有碰撞算子 (叶节点 + 组合子) 的最小接口
//  ShearAwareCollisionOp:  AddSGS 要求 Base 满足的扩展接口
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/math/tensor.hpp>

#include <type_traits>

// Forward declarations
namespace opencal::dynamics {
    struct ExtraDataView;
}
namespace opencal::domain {
    class MacroView;
}

namespace opencal::dynamics {

// ============================================================================
//  编译期能力标志
// ============================================================================

enum class SgsVariant : int {
    None        = 0,
    Smagorinsky = 1,
    Wale        = 2,
};

enum class ForceVariant : int {
    None              = 0,
    Guo               = 1,
    Edm               = 2,
    VelocityShift     = 3,
    Zcs               = 4,
    // --- 标量源项 ---
    ChemicalPotential = 10,
};

// is_scalar_source trait: 检查 SourceScheme 是否为标量源项
template <typename T, typename = void>
struct is_scalar_source : std::false_type {};

template <typename T>
struct is_scalar_source<T, std::void_t<decltype(T::is_scalar)>>
    : std::bool_constant<T::is_scalar> {};

template <typename T>
inline constexpr bool is_scalar_source_v = is_scalar_source<T>::value;

enum class ForceMode {
    VelocityShift,
    SourceTerm,
};

// ============================================================================
//  CollisionOp 概念文档
// ============================================================================
//
// 概念签名 (C++20 伪代码):
//
//   template <typename T, typename Lattice>
//   concept CollisionOp = requires(T op,
//       const real_t f_in[Lattice::Q], real_t rho,
//       const real_t u[Lattice::D], const real_t force[Lattice::D],
//       const void* d_params, real_t f_out[Lattice::Q],
//       core::Index idx, const ExtraDataView* extra)       // ← 新增 (可为 nullptr)
//   {
//       { op.operator()(f_in, rho, u, force, d_params, f_out, idx, extra) } -> same_as<void>;
//       typename T::param_type;
//       { T::has_force }      -> same_as<bool>;
//       { T::has_sgs }        -> same_as<bool>;
//       { T::has_multiphase } -> same_as<bool>;
//       { T::moment_space }   -> same_as<bool>;
//       { T::sgs_variant }    -> same_as<SgsVariant>;
//       { T::force_variant }  -> same_as<ForceVariant>;
//       { op.get_tau(params) }        -> same_as<real_t>;
//       { op.get_omega(params) }      -> same_as<real_t>;
//       { op.get_body_force(params) } -> same_as<Vector<real_t, Lattice::D>>;
//   };
//
// ShearAwareCollisionOp 扩展 (仅 AddSGS 要求):
//
//   template <typename T, typename Lattice>
//   concept ShearAwareCollisionOp = CollisionOp<T, Lattice> &&
//       requires(const void* params, typename T::param_type& p) {
//           { T::get_shear_tau(params) }        -> same_as<real_t>;
//           { T::modify_shear_params(p, tau) }  -> same_as<void>;
//       };
//
// ============================================================================

// 编译期 trait: 检查类型是否满足 CollisionOp 概念 (§3.1a)
// 检查项:
//   - param_type typedef
//   - 5 个静态能力标志 (has_force, has_sgs, has_multiphase, moment_space +
//     sgs_variant → SgsVariant, force_variant → ForceVariant)
//   - 3 个参数访问静态方法 (get_tau, get_omega, get_body_force)
// 注: operator() 签名由 GPU kernel 模板实例化自然检查, SFINAE 不重复验证。
template <typename T, typename Lattice, typename = void>
struct is_collision_op : std::false_type {};

template <typename T, typename Lattice>
struct is_collision_op<T, Lattice,
    std::void_t<
        typename T::param_type,
        // 静态能力标志
        std::enable_if_t<std::is_same_v<decltype(T::has_force), const bool>>,
        std::enable_if_t<std::is_same_v<decltype(T::has_sgs), const bool>>,
        std::enable_if_t<std::is_same_v<decltype(T::has_multiphase), const bool>>,
        std::enable_if_t<std::is_same_v<decltype(T::moment_space), const bool>>,
        std::enable_if_t<std::is_same_v<decltype(T::sgs_variant), const SgsVariant>>,
        std::enable_if_t<std::is_same_v<decltype(T::force_variant), const ForceVariant>>,
        // 参数访问静态方法 (§3.1a)
        decltype(T::get_tau(std::declval<const void*>())),
        decltype(T::get_omega(std::declval<const void*>())),
        decltype(T::get_body_force(std::declval<const void*>()))
    >
> : std::true_type {};

template <typename T, typename Lattice>
inline constexpr bool is_collision_op_v = is_collision_op<T, Lattice>::value;

// ============================================================================
//  ShearAwareCollisionOp SFINAE trait
// ============================================================================

template <typename T, typename Lattice, typename = void>
struct is_shear_aware_collision_op : std::false_type {};

template <typename T, typename Lattice>
struct is_shear_aware_collision_op<T, Lattice,
    std::void_t<
        decltype(T::get_shear_tau(std::declval<const void*>())),
        decltype(T::modify_shear_params(
            std::declval<typename T::param_type&>(), std::declval<core::real_t>()))
    >
> : std::true_type {};

template <typename T, typename Lattice>
inline constexpr bool is_shear_aware_collision_op_v =
    is_shear_aware_collision_op<T, Lattice>::value;

// ============================================================================
//  编译期验证宏 — 在注册时使用 static_assert 确保类型满足概念
// ============================================================================

/// 验证类型 T 满足 CollisionOp<Lattice> 概念。
/// 在 OPENCAL_REGISTER 之前调用:
///   static_assert(is_collision_op_v<BgkCollision<D2Q9>, D2Q9>,
///                 "BgkCollision must satisfy CollisionOp<D2Q9>");
#define OPENCAL_ASSERT_COLLISION_OP(CollisionType, Lattice)                    \
    static_assert(::opencal::dynamics::is_collision_op_v<          \
                      CollisionType, Lattice>,                                 \
                  #CollisionType " must satisfy CollisionOp<" #Lattice ">")

/// 验证类型 T 满足 ShearAwareCollisionOp<Lattice> (供 AddSGS 使用)
#define OPENCAL_ASSERT_SHEAR_AWARE(CollisionType, Lattice)                     \
    static_assert(::opencal::dynamics::is_shear_aware_collision_op_v< \
                      CollisionType, Lattice>,                                 \
                  #CollisionType " must satisfy ShearAwareCollisionOp<" #Lattice ">")

// ============================================================================
//  has_custom_macro_compute trait
// ============================================================================
//  Detects whether a CollisionOp provides a custom macro computation method
//  (const instance method compute_and_write_macro). Used by gather_then_collapse
//  to dispatch between the default LBM path (compute_rho + compute_velocity +
//  half-force correction) and a collision-operator-specific path (e.g. scalar
//  distributions that read advection velocity from a peer distribution).
// ============================================================================

template <typename T, typename Lattice, typename = void>
struct has_custom_macro_compute : std::false_type {};

template <typename T, typename Lattice>
struct has_custom_macro_compute<T, Lattice, std::void_t<
    decltype(std::declval<const T&>().compute_and_write_macro(
        std::declval<const core::real_t*>(),                     // f_in[Q]
        std::declval<core::Index>(),                              // idx
        std::declval<const ExtraDataView*>(),                     // extra
        std::declval<core::real_t&>(),                            // rho (out)
        std::declval<core::real_t*>(),                            // u[D] (out)
        std::declval<domain::MacroView&>(),                      // macro
        std::declval<const core::Vector<core::real_t, Lattice::D>&>()  // force
    ))
>> : std::true_type {};

template <typename T, typename Lattice>
inline constexpr bool has_custom_macro_compute_v =
    has_custom_macro_compute<T, Lattice>::value;

// ============================================================================
//  has_extended_relax trait
// ============================================================================
//  Detects whether a Transform provides extended_relax — a method that handles
//  equilibrium + force moments + relaxation internally, receiving the full
//  collision context (m, rho, u, force, params, m_out, idx, extra).
//  Used by LiftToMomentSpace to dispatch between the standard two-step
//  (equilibrium + relax_moments) and the extended single-step path.

template <typename T, typename Lattice, typename = void>
struct has_extended_relax : std::false_type {};

template <typename T, typename Lattice>
struct has_extended_relax<T, Lattice, std::void_t<
    decltype(T::extended_relax(
        std::declval<const core::real_t*>(),      // m[Q]
        std::declval<core::real_t>(),              // rho
        std::declval<const core::real_t*>(),       // u[D]
        std::declval<const core::real_t*>(),       // force[D]
        std::declval<const typename T::param_type&>(), // params
        std::declval<core::real_t*>(),             // m_out[Q]
        std::declval<core::Index>(),               // idx
        std::declval<const ExtraDataView*>()       // extra
    ))
>> : std::true_type {};

template <typename T, typename Lattice>
inline constexpr bool has_extended_relax_v = has_extended_relax<T, Lattice>::value;

// ============================================================================
//  get_force_variant helper trait
// ============================================================================
//  Transforms may optionally expose force_variant.  When absent the default
//  ForceVariant::None is used.  LiftToMomentSpace propagates this to the
//  ComposedDynamics layer so that MacroCompute dispatch (ZCS vs. standard)
//  works correctly without wrapping with AddSource.

template <typename T, typename = void>
struct get_force_variant {
    static constexpr ForceVariant value = ForceVariant::None;
};

template <typename T>
struct get_force_variant<T, std::void_t<decltype(T::force_variant)>> {
    static constexpr ForceVariant value = T::force_variant;
};

} // namespace opencal::dynamics

