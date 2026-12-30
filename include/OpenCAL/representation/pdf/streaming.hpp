#pragma once

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/link_table.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <algorithm>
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
     * @brief In-place pull streaming for the single-buffer layout.
     *
     * A logical direction q at parity p occupies slot q when p is even and
     * slot opp[q] when p is odd. For one opposite pair (q, r) the swap edge
     * between node y and x = y + c_q exchanges slot s(q, p) at y with slot
     * s(r, p) at x: after the exchange x holds streamed q and y holds streamed
     * r under the next parity mapping. Each physical slot belongs to exactly one
     * edge, so the pass has no read/write race across nodes and its tasks can
     * run in any order.
     *
     * The link table is the single source of the closure rule: a closed link
     * keeps the opposite-direction value (the half-way bounce-back closure),
     * an inner swap edge is owned by the inner phase when a partition is in
     * use, and one-sided links copy only into the fluid endpoint while leaving
     * boundary-written states and post-collision solid updates intact.
     *
     * With a partition, `InnerEdges` only processes links whose both endpoints
     * are inner, and `RemainingEdges` processes every other link. Without a
     * partition the remaining phase performs the full streaming pass.
     *
     * `run_range(begin, end, body)` is the execution policy over the task space.
     * Inner edges are split into fixed-size chunks of the inner list; remaining
     * edges are split into rows so the per-node link lookup stays sequential by
     * row.
     */
    template <typename Lattice, typename RunRange>
    void stream_pdf_in_place(PdfView<Lattice> &pdfs, int parity, const domain::LinkTable &links,
                             const PdfStreamPartition *partition, PdfStreamPhase phase,
                             RunRange &&run_range)
    {
        constexpr int Q = Lattice::Q;
        const core::Index nx = pdfs.nx();
        const core::Index ny = pdfs.ny();
        const core::Index nz = pdfs.nz();
        const bool inner_phase = phase == PdfStreamPhase::InnerEdges;
        const bool split_phases = partition != nullptr;

        if (inner_phase && partition == nullptr)
            return;

        // Opposite pairs (q, r) with q < r.  Direction 0 is the rest
        // direction: it stays in its slot under both parities and needs no
        // exchange.
        int pair_first[Q] = {};
        int pair_second[Q] = {};
        int pair_count = 0;
        for (int q = 1; q < Q; ++q)
        {
            const int r = Lattice::opp_at(q);
            if (q >= r)
                continue;
            pair_first[pair_count] = q;
            pair_second[pair_count] = r;
            ++pair_count;
        }

        const domain::LinkTableEntry<Q> *entries = nullptr;
        if (links.q() == Q && links.node_count() > 0)
            entries = &links.entry<Q>(0);

        if (inner_phase)
        {
            const core::Index inner_count = static_cast<core::Index>(partition->inner_nodes.size());
            if (inner_count == 0)
                return;
            constexpr core::Index kChunk = 256;
            const core::Index chunks = (inner_count + kChunk - 1) / kChunk;
            const core::Index *inner = partition->inner_nodes.data();
            run_range(0, static_cast<core::Index>(pair_count) * chunks,
                      [&](core::Index task)
                      {
                          const int pair = static_cast<int>(task / chunks);
                          const core::Index chunk_begin = (task % chunks) * kChunk;
                          const core::Index chunk_end = std::min(chunk_begin + kChunk, inner_count);
                          const int q = pair_first[pair];
                          const int r = pair_second[pair];
                          core::real_t *slot_q = pdfs.slot_data(q, parity);
                          core::real_t *slot_r = pdfs.slot_data(r, parity);
                          for (core::Index i = chunk_begin; i < chunk_end; ++i)
                          {
                              const core::Index y = inner[i];
                              const auto &entry = entries[y];
                              if (entry.closure[q] !=
                                  static_cast<std::uint8_t>(domain::LinkClosure::InnerSwap))
                                  continue;
                              const core::Index x = static_cast<core::Index>(entry.neighbor[q]);
                              const core::real_t from_y = slot_q[y];
                              slot_q[y] = slot_r[x];
                              slot_r[x] = from_y;
                          }
                      });
            return;
        }

        const core::Index rows = ny * nz;
        run_range(0, static_cast<core::Index>(pair_count) * rows,
                  [&](core::Index task)
                  {
                      const int pair = static_cast<int>(task / rows);
                      const core::Index row = task % rows;
                      const core::Index row_base = row * nx;
                      const int q = pair_first[pair];
                      const int r = pair_second[pair];
                      core::real_t *slot_q = pdfs.slot_data(q, parity);
                      core::real_t *slot_r = pdfs.slot_data(r, parity);
                      for (core::Index ix = 0; ix < nx; ++ix)
                      {
                          const core::Index y = row_base + ix;
                          const auto &entry = entries[y];
                          const auto closure = static_cast<domain::LinkClosure>(entry.closure[q]);
                          if (closure == domain::LinkClosure::Closed)
                              continue;
                          if (closure == domain::LinkClosure::InnerSwap && split_phases)
                              continue;
                          const core::Index x = static_cast<core::Index>(entry.neighbor[q]);
                          if (closure == domain::LinkClosure::InnerSwap ||
                              closure == domain::LinkClosure::OuterSwap)
                          {
                              const core::real_t from_y = slot_q[y];
                              slot_q[y] = slot_r[x];
                              slot_r[x] = from_y;
                          }
                          else if (closure == domain::LinkClosure::WriteNeighbor)
                          {
                              slot_r[x] = slot_q[y];
                          }
                          else
                          {
                              slot_q[y] = slot_r[x];
                          }
                      }
                  });
    }

    /// Serial execution of one streaming phase.
    template <typename Lattice>
    void stream_pdf_in_place(PdfView<Lattice> &pdfs, int parity, const domain::LinkTable &links,
                             const PdfStreamPartition *partition, PdfStreamPhase phase)
    {
        stream_pdf_in_place<Lattice>(pdfs, parity, links, partition, phase,
                                     [](core::Index begin, core::Index end, auto &&body)
                                     {
                                         for (core::Index task = begin; task < end; ++task)
                                             body(task);
                                     });
    }

    /// Full streaming pass without a phase partition.
    template <typename Lattice>
    void stream_pdf_in_place(PdfView<Lattice> &pdfs, int parity, const domain::LinkTable &links)
    {
        stream_pdf_in_place<Lattice>(pdfs, parity, links, nullptr, PdfStreamPhase::RemainingEdges);
    }

} // namespace opencal::representation::pdf
