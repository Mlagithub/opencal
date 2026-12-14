#pragma once

#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>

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
 * @brief Sample the momentum exchanged with a wall from a PDF field view.
 *
 * Halfway bounce-back leaves the reflected population `f_i` on the wall node
 * for every direction `i` that faces a fluid node.  That population carries
 * momentum away from the wall, while its counterpart arrived from the fluid,
 * so the momentum the wall gains is `-2 * c_i * f_i`.
 *
 * Only directions with a fluid neighbour may be included: summing over all
 * directions without that filter cancels identically, because the sum of
 * `c_i * f_i` and the same sum with reversed directions are equal and opposite.
 */
template <typename Lattice>
ForceSnapshot sample_momentum_exchange(
    const domain::AnyFieldView& view,
    const domain::FlagField& flags,
    core::Index nx, core::Index ny, core::Index nz,
    core::span<const core::Index> wall_nodes,
    int parity)
{
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;

    std::array<const core::real_t*, Q> outgoing{};
    for (int i = 0; i < Q; ++i)
        outgoing[i] = view.data(parity * Q + i);

    ForceSnapshot snapshot;
    snapshot.node_force.reserve(wall_nodes.size());

    for (const core::Index idx : wall_nodes) {
        core::Vector<core::real_t, 3> force{};
        for (int i = 0; i < Q; ++i) {
            const auto neighbor = domain::BlockDomain::neighbor_static<Lattice>(
                idx, i, nx, ny, nz);
            if (!neighbor || flags.get_flag(*neighbor) != NodeFlag::FLUID)
                continue;
            const core::real_t f = outgoing[i][idx];
            for (int d = 0; d < D; ++d)
                force[d] -= 2.0 * f * static_cast<core::real_t>(Lattice::c[i][d]);
        }
        snapshot.node_force.push_back(force);
    }

    return snapshot;
}

} // namespace opencal::observers
