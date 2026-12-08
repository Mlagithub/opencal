#pragma once

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>

#include <array>
#include <vector>

namespace opencal::observers {

/**
 * @brief Momentum-exchange force sampled on boundary nodes.
 *
 * A force observer must not depend on how the distribution is stored.  The
 * sampler reads a read-only field view, so the same snapshot can be produced
 * by any backend; the observer only sums it and applies reference quantities.
 */
struct ForceSnapshot {
    /// Per-boundary-node contribution, in the same order as the sampled nodes.
    std::vector<core::Vector<core::real_t, 3>> node_force;

    core::Vector<core::real_t, 3> total() const {
        core::Vector<core::real_t, 3> sum{};
        for (const auto& f : node_force)
            for (int d = 0; d < 3; ++d)
                sum[d] += f[d];
        return sum;
    }
};

/**
 * @brief Sample momentum exchange from a PDF field view.
 *
 * The distribution store lays components out parity-major: component
 * `parity * Q + q`.  `Lattice` supplies the opposite direction and the
 * discrete velocity, which belong to the discretisation rather than the
 * storage.  The component pointers are hoisted out of the node loop because
 * a view resolves a component through a function pointer.
 */
template <typename Lattice>
ForceSnapshot sample_momentum_exchange(
    const domain::AnyFieldView& view,
    core::span<const core::Index> boundary_nodes,
    int parity)
{
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;

    std::array<const core::real_t*, Q> forward{};
    std::array<const core::real_t*, Q> backward{};
    for (int i = 0; i < Q; ++i) {
        forward[i] = view.data(parity * Q + i);
        backward[i] = view.data(parity * Q + Lattice::opp[i]);
    }

    ForceSnapshot snapshot;
    snapshot.node_force.reserve(boundary_nodes.size());

    for (const core::Index idx : boundary_nodes) {
        core::Vector<core::real_t, 3> force{};
        for (int i = 0; i < Q; ++i) {
            const core::real_t diff = forward[i][idx] + backward[i][idx];
            for (int d = 0; d < D; ++d)
                force[d] += diff * static_cast<core::real_t>(Lattice::c[i][d]);
        }
        snapshot.node_force.push_back(force);
    }

    return snapshot;
}

} // namespace opencal::observers
