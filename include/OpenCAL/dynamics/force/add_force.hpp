#pragma once
// ============================================================================
//  add_force.hpp — AddForce 兼容别名
// ============================================================================
//
//  AddForce 现在是 AddSource 的别名。所有现有代码无需修改。
//  新代码请直接使用 AddSource (dynamics/combinator/add_source.hpp)。
//
// ============================================================================

#include <OpenCAL/dynamics/combinator/add_source.hpp>

namespace opencal::dynamics {

template <typename BaseCollision, typename ForceScheme, typename Lattice>
using AddForce = AddSource<BaseCollision, ForceScheme, Lattice>;

} // namespace opencal::dynamics
