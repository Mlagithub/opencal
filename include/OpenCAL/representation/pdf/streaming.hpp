#pragma once

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <cstdint>
#include <vector>

namespace opencal::representation::pdf
{

    /**
     * @brief Node partition used by the two-phase single-buffer streaming pass.
     *
     * `inner_nodes` references the classifier's inner list. `deep_inner_nodes`
     * contains inner nodes whose Q neighbors are all inner; those nodes can be
     * streamed and collided before the halo wait because their edges never touch
     * an outer node. `late_nodes` contains the remaining fluid nodes (inner nodes
     * adjacent to an outer node plus all outer nodes) that must wait until the
     * boundary stage has read the old outer state.
     */
    struct PdfStreamPartition
    {
        core::span<const core::Index> inner_nodes;
        std::vector<core::Index> deep_inner_nodes;
        std::vector<core::Index> late_nodes;
        std::vector<std::uint64_t> inner_bits;
        core::Index num_nodes = 0;

        bool is_inner_node(core::Index node) const
        {
            if (node >= num_nodes)
                return false;
            const core::Index word = node >> 6;
            if (word >= inner_bits.size())
                return false;
            return ((inner_bits[word] >> (node & 63)) & 1ULL) != 0;
        }
    };

    /// Build the phase partition from the block's classifier lists. The inner
    /// span points into `lists`, which must outlive the returned partition.
    template <typename Lattice>
    PdfStreamPartition make_stream_partition(const domain::IndexLists &lists, core::Index nx,
                                             core::Index ny, core::Index nz)
    {
        PdfStreamPartition partition;
        partition.inner_nodes = lists.inner_nodes();
        partition.num_nodes = nx * ny * nz;
        partition.inner_bits.assign(static_cast<std::size_t>((partition.num_nodes + 63) / 64), 0);

        for (core::Index node : partition.inner_nodes)
            partition.inner_bits[node >> 6] |= 1ULL << (node & 63);

        const domain::GridGeometry grid(nx, ny, nz);
        for (core::Index node : partition.inner_nodes)
        {
            const core::LatticeIndex cell = grid.coords(node);
            bool deep = true;
            for (int i = 0; i < Lattice::Q; ++i)
            {
                const int neighbor_x = cell.x + Lattice::c[i][0];
                const int neighbor_y = cell.y + Lattice::c[i][1];
                const int neighbor_z = cell.z + (Lattice::D > 2 ? Lattice::c[i][2] : 0);
                if (neighbor_x < 0 || neighbor_y < 0 || neighbor_z < 0 ||
                    neighbor_x >= static_cast<int>(nx) || neighbor_y >= static_cast<int>(ny) ||
                    neighbor_z >= static_cast<int>(nz))
                {
                    deep = false;
                    break;
                }
                const core::Index neighbor =
                    grid.flat_index(core::LatticeIndex{neighbor_x, neighbor_y, neighbor_z});
                if (!partition.is_inner_node(neighbor))
                {
                    deep = false;
                    break;
                }
            }
            if (deep)
                partition.deep_inner_nodes.push_back(node);
            else
                partition.late_nodes.push_back(node);
        }
        for (core::Index node : lists.outer_nodes())
            partition.late_nodes.push_back(node);
        return partition;
    }

    /**
     * @brief In-place pull streaming for the single-buffer AA layout.
     *
     * A logical direction q at parity p occupies slot q when p is even and
     * slot opp[q] when p is odd. For one opposite pair (q, r) the swap edge
     * between node y and x = y + c_q exchanges slot s(q, p) at y with slot
     * s(r, p) at x: after the exchange x holds streamed q and y holds streamed
     * r under the next parity mapping. Each physical slot belongs to exactly one
     * edge, so the pass has no read/write race across nodes.
     *
     * A neighbor that is out of range or flagged as a physical envelope is
     * skipped; its slot then keeps the opposite-direction value, which is exactly
     * the half-way bounce-back closure the pull gather would use. Non-fluid
     * nodes are only read, never overwritten, so boundary-written states and
     * post-collision solid updates still see their pre-step values.
     *
     * With a partition, `InnerEdges` only exchanges edges whose two endpoints are
     * inner nodes, and `RemainingEdges` exchanges every other edge. Without a
     * partition the remaining phase performs the full streaming pass.
     */
    template <typename Lattice>
    void stream_pdf_in_place(PdfView<Lattice> &pdfs, int parity, const domain::FlagField *flags,
                             const PdfStreamPartition *partition, PdfStreamPhase phase)
    {
        constexpr int Q = Lattice::Q;
        const core::Index num_nodes = pdfs.num_nodes();
        const domain::GridGeometry geometry(pdfs.nx(), pdfs.ny(), pdfs.nz(), pdfs.per_x(),
                                            pdfs.per_y(), pdfs.per_z());
        const bool has_flags = flags != nullptr;
        const int next_parity = 1 - parity;
        const bool inner_phase = phase == PdfStreamPhase::InnerEdges;

        if (inner_phase && partition == nullptr)
            return;

        auto is_envelope = [&](core::Index node)
        { return has_flags && flags->get_flag(node) == NodeFlag::PHYSICAL_ENVELOPE; };
        auto is_fluid = [&](core::Index node)
        { return !has_flags || flags->get_flag(node) == NodeFlag::FLUID; };

        for (int q = 1; q < Q; ++q)
        {
            const int r = Lattice::opp[q];
            if (q >= r)
                continue;

            if (inner_phase)
            {
                for (core::Index y : partition->inner_nodes)
                {
                    const auto neighbor = geometry.neighbor_index<Lattice>(y, q);
                    if (!neighbor)
                        continue;
                    const core::Index x = *neighbor;
                    if (!partition->is_inner_node(x))
                        continue;

                    const core::real_t from_y = pdfs.read(y, q, parity);
                    const core::real_t from_x = pdfs.read(x, r, parity);
                    pdfs.write(x, q, next_parity) = from_y;
                    pdfs.write(y, r, next_parity) = from_x;
                }
                continue;
            }

            for (core::Index y = 0; y < num_nodes; ++y)
            {
                const auto neighbor = geometry.neighbor_index<Lattice>(y, q);
                if (!neighbor)
                    continue;
                const core::Index x = *neighbor;

                const bool both_inner = partition != nullptr && partition->is_inner_node(y) &&
                                        partition->is_inner_node(x);
                if (both_inner)
                    continue;

                if (is_envelope(y) || is_envelope(x))
                    continue;

                const bool fluid_y = is_fluid(y);
                const bool fluid_x = is_fluid(x);
                if (!fluid_y && !fluid_x)
                    continue;

                const core::real_t from_y = pdfs.read(y, q, parity);
                const core::real_t from_x = pdfs.read(x, r, parity);

                if (fluid_y && fluid_x)
                {
                    pdfs.write(x, q, next_parity) = from_y;
                    pdfs.write(y, r, next_parity) = from_x;
                }
                else if (fluid_x)
                {
                    pdfs.write(x, q, next_parity) = from_y;
                }
                else
                {
                    pdfs.write(y, r, next_parity) = from_x;
                }
            }
        }
    }

    /// Full streaming pass without a phase partition.
    template <typename Lattice>
    void stream_pdf_in_place(PdfView<Lattice> &pdfs, int parity, const domain::FlagField *flags)
    {
        stream_pdf_in_place<Lattice>(pdfs, parity, flags, nullptr, PdfStreamPhase::RemainingEdges);
    }

} // namespace opencal::representation::pdf
