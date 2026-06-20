#pragma once
// ============================================================================
//  no_multiphase.hpp — NoMultiphase 策略 (默认单相流)
// ============================================================================
//  空实现 — compute_node_force 不做任何事。
//  作为 ComposedDynamics 的默认 MultiphaseInteraction 模板参数。

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_view.hpp>

namespace opencal::dynamics {

struct NoMultiphase {
    template <typename Lattice>
    void compute_node_force(domain::PdfView<Lattice>&,
                            domain::ForceView&,
                            core::Index) const {}
};

} // namespace opencal::dynamics
