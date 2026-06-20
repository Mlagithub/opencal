#pragma once
// ============================================================================
//  multiphase_concept.hpp — MultiphaseInteraction 概念文档
// ============================================================================
//
//  概念签名 (C++20 伪代码):
//
//    template <typename T, typename Lattice>
//    concept MultiphaseInteraction = requires(T interaction,
//        domain::PdfView<Lattice>& pdfs,
//        domain::ForceView& force_view,
//        core::Index idx) {
//        { interaction.compute_node_force(pdfs, force_view, idx) } -> same_as<void>;
//    };
//
//  在 pre_collision_hook 中逐节点调用。
//  计算结果写入 ForceView，由 AddForce 组合子在碰撞阶段消费。
//
//  设计决策 D12: 多相相互作用力在碰撞前计算 (pre_collision)，
//  而非在碰撞内部。这保证了 CollisionOp 的局部性（不需要邻居访问）。
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_view.hpp>

namespace opencal::dynamics {

// SFINAE trait — 编译期检查类型是否为 MultiphaseInteraction
template <typename T, typename Lattice, typename = void>
struct is_multiphase_interaction : std::false_type {};

template <typename T, typename Lattice>
struct is_multiphase_interaction<T, Lattice,
    std::void_t<
        decltype(std::declval<T>().compute_node_force(
            std::declval<domain::PdfView<Lattice>&>(),
            std::declval<domain::ForceView&>(),
            std::declval<core::Index>()))
    >
> : std::true_type {};

template <typename T, typename Lattice>
inline constexpr bool is_multiphase_interaction_v =
    is_multiphase_interaction<T, Lattice>::value;

} // namespace opencal::dynamics
