#pragma once

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/index_lists.hpp>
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

    /// Flat-array offset of the neighbour reached by stepping along
    /// `direction`, for a grid whose rows are `nx` nodes wide and whose planes
    /// hold `nx * ny` nodes.  Only meaningful when the neighbour stays inside
    /// the array, which an inner node's neighbours always do.
    template <typename Lattice>
    constexpr core::Index direction_offset(int direction, core::Index nx, core::Index ny)
    {
        core::Index offset = static_cast<core::Index>(Lattice::c_at(direction, 0));
        if constexpr (Lattice::D >= 2)
            offset += static_cast<core::Index>(Lattice::c_at(direction, 1)) * nx;
        if constexpr (Lattice::D >= 3)
            offset += static_cast<core::Index>(Lattice::c_at(direction, 2)) * nx * ny;
        return offset;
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
     * A neighbor that is out of range or flagged as a physical envelope is
     * skipped; its slot then keeps the opposite-direction value, which is exactly
     * the half-way bounce-back closure the pull gather would use. Non-fluid
     * nodes are only read, never overwritten, so boundary-written states and
     * post-collision solid updates still see their pre-step values.
     *
     * With a partition, `InnerEdges` only exchanges edges whose two endpoints are
     * inner nodes, and `RemainingEdges` exchanges every other edge. Without a
     * partition the remaining phase performs the full streaming pass.
     *
     * `run_range(begin, end, body)` is the execution policy over the task space.
     * Inner edges are split into fixed-size chunks of the inner list; remaining
     * edges are split into rows, so the neighbour of a node is a per-row base
     * offset plus one integer add, and only the two x boundary columns need the
     * wrap or out-of-range decision.
     */
    template <typename Lattice, typename RunRange>
    void stream_pdf_in_place(PdfView<Lattice> &pdfs, int parity, const domain::FlagField *flags,
                             const PdfStreamPartition *partition, PdfStreamPhase phase,
                             RunRange &&run_range)
    {
        constexpr int Q = Lattice::Q;
        const core::Index nx = pdfs.nx();
        const core::Index ny = pdfs.ny();
        const core::Index nz = pdfs.nz();
        const bool inner_phase = phase == PdfStreamPhase::InnerEdges;
        const bool has_flags = flags != nullptr;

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

        auto is_envelope = [&](core::Index node)
        { return has_flags && flags->get_flag(node) == NodeFlag::PHYSICAL_ENVELOPE; };
        auto is_fluid = [&](core::Index node)
        { return !has_flags || flags->get_flag(node) == NodeFlag::FLUID; };

        if (inner_phase)
        {
            const core::Index inner_count = static_cast<core::Index>(partition->inner_nodes.size());
            if (inner_count == 0)
                return;
            // Every neighbour of an inner node is inside the array, so the
            // neighbour needs no coordinate conversion.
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
                          const core::Index offset = direction_offset<Lattice>(q, nx, ny);
                          for (core::Index i = chunk_begin; i < chunk_end; ++i)
                          {
                              const core::Index y = inner[i];
                              const core::Index x = y + offset;
                              if (!partition->is_inner_node(x))
                                  continue;
                              const core::real_t from_y = slot_q[y];
                              slot_q[y] = slot_r[x];
                              slot_r[x] = from_y;
                          }
                      });
            return;
        }

        const core::Index rows = ny * nz;
        const bool per_x = pdfs.per_x();
        const bool per_y = pdfs.per_y();
        const bool per_z = pdfs.per_z();
        run_range(0, static_cast<core::Index>(pair_count) * rows,
                  [&](core::Index task)
                  {
                      const int pair = static_cast<int>(task / rows);
                      const core::Index row = task % rows;
                      const core::Index y_row = row % ny;
                      const core::Index z_row = row / ny;
                      const int q = pair_first[pair];
                      const int r = pair_second[pair];

                      const int step_x = Lattice::c_at(q, 0);
                      const int step_y = Lattice::D >= 2 ? Lattice::c_at(q, 1) : 0;
                      const int step_z = Lattice::D >= 3 ? Lattice::c_at(q, 2) : 0;

                      // The row's y and z neighbour is resolved once.  A step
                      // that leaves the grid either wraps to the opposite side
                      // or invalidates the whole row.
                      int neighbor_y = static_cast<int>(y_row) + step_y;
                      if (neighbor_y < 0 || neighbor_y >= static_cast<int>(ny))
                      {
                          if (!per_y)
                              return;
                          neighbor_y = step_y > 0 ? 0 : static_cast<int>(ny) - 1;
                      }
                      int neighbor_z = static_cast<int>(z_row) + step_z;
                      if (neighbor_z < 0 || neighbor_z >= static_cast<int>(nz))
                      {
                          if (!per_z)
                              return;
                          neighbor_z = step_z > 0 ? 0 : static_cast<int>(nz) - 1;
                      }

                      const core::Index row_base = (z_row * ny + y_row) * nx;
                      const core::Index neighbor_row_base =
                          (static_cast<core::Index>(neighbor_z) * ny +
                           static_cast<core::Index>(neighbor_y)) *
                          nx;
                      const core::Index row_delta = neighbor_row_base - row_base;

                      core::real_t *slot_q = pdfs.slot_data(q, parity);
                      core::real_t *slot_r = pdfs.slot_data(r, parity);

                      auto exchange = [&](core::Index y, core::Index x)
                      {
                          const bool both_inner = partition != nullptr &&
                                                  partition->is_inner_node(y) &&
                                                  partition->is_inner_node(x);
                          if (both_inner)
                              return;
                          if (is_envelope(y) || is_envelope(x))
                              return;
                          const bool fluid_y = is_fluid(y);
                          const bool fluid_x = is_fluid(x);
                          if (!fluid_y && !fluid_x)
                              return;
                          if (fluid_y && fluid_x)
                          {
                              const core::real_t from_y = slot_q[y];
                              slot_q[y] = slot_r[x];
                              slot_r[x] = from_y;
                          }
                          else if (fluid_x)
                          {
                              slot_r[x] = slot_q[y];
                          }
                          else
                          {
                              slot_q[y] = slot_r[x];
                          }
                      };

                      if (step_x == 0)
                      {
                          for (core::Index ix = 0; ix < nx; ++ix)
                          {
                              const core::Index y = row_base + ix;
                              exchange(y, y + row_delta);
                          }
                          return;
                      }

                      // Columns whose x neighbour stays in the row share one
                      // constant offset; the boundary column wraps or is
                      // skipped.  With nx == 1 the interior range is empty and
                      // the single column is the boundary column.
                      const core::Index interior_begin = step_x > 0 ? 0 : 1;
                      const core::Index interior_end = step_x > 0 ? nx - 1 : nx;
                      const core::Index step_delta = row_delta + step_x;
                      for (core::Index ix = interior_begin; ix < interior_end; ++ix)
                      {
                          const core::Index y = row_base + ix;
                          exchange(y, y + step_delta);
                      }
                      const core::Index boundary_column = step_x > 0 ? nx - 1 : 0;
                      if (per_x)
                      {
                          const core::Index wrapped_column = step_x > 0 ? 0 : nx - 1;
                          exchange(row_base + boundary_column, neighbor_row_base + wrapped_column);
                      }
                  });
    }

    /// Serial execution of one streaming phase.
    template <typename Lattice>
    void stream_pdf_in_place(PdfView<Lattice> &pdfs, int parity, const domain::FlagField *flags,
                             const PdfStreamPartition *partition, PdfStreamPhase phase)
    {
        stream_pdf_in_place<Lattice>(pdfs, parity, flags, partition, phase,
                                     [](core::Index begin, core::Index end, auto &&body)
                                     {
                                         for (core::Index task = begin; task < end; ++task)
                                             body(task);
                                     });
    }

    /// Full streaming pass without a phase partition.
    template <typename Lattice>
    void stream_pdf_in_place(PdfView<Lattice> &pdfs, int parity, const domain::FlagField *flags)
    {
        stream_pdf_in_place<Lattice>(pdfs, parity, flags, nullptr, PdfStreamPhase::RemainingEdges);
    }

} // namespace opencal::representation::pdf
