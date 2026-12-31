#pragma once

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/link_table.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace opencal::representation::pdf
{

    /// Contiguous flat-index segment lying within a single `(y, z)` row.
    struct NodeRun
    {
        core::Index begin = 0;
        core::Index count = 0;
    };

    /// Half-open axis-aligned brick `[x0, x1) × [y0, y1) × [z0, z1)` whose cells
    /// all belong to `deep_inner_nodes`.
    struct PdfBrick
    {
        int x0 = 0;
        int x1 = 0;
        int y0 = 0;
        int y1 = 0;
        int z0 = 0;
        int z1 = 0;
    };

    /**
     * @brief Node partition used by the two-phase single-buffer streaming pass.
     *
     * `inner_nodes` references the classifier's inner list. `deep_inner_nodes`
     * contains inner nodes whose Q neighbors are all inner; those nodes can be
     * streamed and collided before the halo wait because their edges never touch
     * an outer node. `late_nodes` contains the remaining fluid nodes (inner nodes
     * adjacent to an outer node plus all outer nodes) that must wait until the
     * boundary stage has read the old outer state.
     *
     * When brick-fused execution is enabled, full deep bricks own their
     * internal swap edges so the streaming exchange and collision run while the
     * brick stays resident in L1/L2 cache.
     */
    struct PdfStreamPartition
    {
        static constexpr int kBrickX = 32;
        static constexpr int kBrickY = 8;
        static constexpr int kBrickZ = 4;

        core::span<const core::Index> inner_nodes;
        std::vector<core::Index> deep_inner_nodes;
        std::vector<core::Index> late_nodes;
        std::vector<NodeRun> deep_inner_runs;
        std::vector<NodeRun> non_brick_deep_inner_runs;
        std::vector<NodeRun> late_runs;
        std::vector<PdfBrick> full_deep_bricks;
        std::vector<core::Index> non_interior_inner_nodes;
        std::vector<core::Index> remaining_edge_nodes;
        std::vector<std::uint64_t> inner_bits;
        std::vector<std::uint64_t> deep_inner_bits;
        std::vector<std::uint64_t> full_brick_bits;
        core::Index nx = 0;
        core::Index ny = 0;
        core::Index nz = 0;
        int brick_origin_x = 0;
        int brick_origin_y = 0;
        int brick_origin_z = 0;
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

        bool is_deep_inner_node(core::Index node) const
        {
            if (node >= num_nodes)
                return false;
            const core::Index word = node >> 6;
            if (word >= deep_inner_bits.size())
                return false;
            return ((deep_inner_bits[word] >> (node & 63)) & 1ULL) != 0;
        }

        bool is_in_full_brick(core::Index node) const
        {
            if (node >= num_nodes)
                return false;
            const core::Index word = node >> 6;
            if (word >= full_brick_bits.size())
                return false;
            return ((full_brick_bits[word] >> (node & 63)) & 1ULL) != 0;
        }

        /// True when both endpoints belong to the same non-overlapping brick
        /// and are adjacent in memory coordinates (excluding periodic wraps on
        /// grids smaller than one brick).
        bool same_full_brick(core::Index first, core::Index second) const
        {
            if (!is_in_full_brick(first) || !is_in_full_brick(second) || nx == 0 || ny == 0)
                return false;
            const core::Index plane = nx * ny;
            const int first_z = static_cast<int>(first / plane);
            const core::Index first_rem = first - static_cast<core::Index>(first_z) * plane;
            const int first_y = static_cast<int>(first_rem / nx);
            const int first_x =
                static_cast<int>(first_rem - static_cast<core::Index>(first_y) * nx);

            const int second_z = static_cast<int>(second / plane);
            const core::Index second_rem = second - static_cast<core::Index>(second_z) * plane;
            const int second_y = static_cast<int>(second_rem / nx);
            const int second_x =
                static_cast<int>(second_rem - static_cast<core::Index>(second_y) * nx);

            if (std::abs(first_x - second_x) > 1 || std::abs(first_y - second_y) > 1 ||
                std::abs(first_z - second_z) > 1)
                return false;

            if (first_x < brick_origin_x || first_y < brick_origin_y || first_z < brick_origin_z ||
                second_x < brick_origin_x || second_y < brick_origin_y || second_z < brick_origin_z)
                return false;

            const int brick_z = nz > 1 ? kBrickZ : 1;
            return ((first_x - brick_origin_x) / kBrickX) ==
                       ((second_x - brick_origin_x) / kBrickX) &&
                   ((first_y - brick_origin_y) / kBrickY) ==
                       ((second_y - brick_origin_y) / kBrickY) &&
                   ((first_z - brick_origin_z) / brick_z) ==
                       ((second_z - brick_origin_z) / brick_z);
        }
    };

    /// Build sorted, row-aligned contiguous runs from a node index list.
    inline std::vector<NodeRun> build_contiguous_runs(const std::vector<core::Index> &nodes,
                                                      core::Index nx)
    {
        std::vector<NodeRun> runs;
        if (nodes.empty() || nx == 0)
            return runs;
        std::vector<core::Index> sorted = nodes;
        std::sort(sorted.begin(), sorted.end());
        core::Index run_begin = sorted[0];
        core::Index run_count = 1;
        core::Index run_row = run_begin / nx;
        for (std::size_t index = 1; index < sorted.size(); ++index)
        {
            const core::Index node = sorted[index];
            const core::Index row = node / nx;
            if (node == run_begin + run_count && row == run_row)
            {
                ++run_count;
            }
            else if (node != run_begin + run_count - 1)
            {
                runs.push_back(NodeRun{run_begin, run_count});
                run_begin = node;
                run_count = 1;
                run_row = row;
            }
        }
        runs.push_back(NodeRun{run_begin, run_count});
        return runs;
    }

    /// Build the phase partition from the block's classifier lists. The inner
    /// span points into `lists`, which must outlive the returned partition.
    template <typename Lattice>
    PdfStreamPartition make_stream_partition(const domain::IndexLists &lists, core::Index nx,
                                             core::Index ny, core::Index nz)
    {
        PdfStreamPartition partition;
        partition.inner_nodes = lists.inner_nodes();
        partition.nx = nx;
        partition.ny = ny;
        partition.nz = nz;
        partition.num_nodes = nx * ny * nz;
        const std::size_t word_count = static_cast<std::size_t>((partition.num_nodes + 63) / 64);
        partition.inner_bits.assign(word_count, 0);
        partition.deep_inner_bits.assign(word_count, 0);
        partition.full_brick_bits.assign(word_count, 0);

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
            {
                partition.deep_inner_nodes.push_back(node);
                partition.deep_inner_bits[node >> 6] |= 1ULL << (node & 63);
            }
            else
            {
                partition.late_nodes.push_back(node);
            }
        }
        for (core::Index node : lists.outer_nodes())
            partition.late_nodes.push_back(node);

        partition.deep_inner_runs = build_contiguous_runs(partition.deep_inner_nodes, nx);
        partition.late_runs = build_contiguous_runs(partition.late_nodes, nx);

        // Tile the interior with regular non-overlapping bricks starting at the
        // minimum deep-inner coordinates, so bricks align with the active core
        // regardless of halo width or periodicity while ownership stays an
        // integer division with no lookup table.
        const int extent_x = static_cast<int>(nx);
        const int extent_y = static_cast<int>(ny);
        const int extent_z = static_cast<int>(nz);
        const int step_z = extent_z > 1 ? PdfStreamPartition::kBrickZ : 1;
        const int min_y = extent_y >= 2 ? 2 : 1;
        int limit_x = extent_x;
        int limit_y = extent_y;
        int limit_z = extent_z;
        if (!partition.deep_inner_nodes.empty())
        {
            int min_x = extent_x;
            int min_y_coord = extent_y;
            int min_z = extent_z;
            int max_x = 0;
            int max_y_coord = 0;
            int max_z = 0;
            const core::Index plane = nx * ny;
            for (core::Index node : partition.deep_inner_nodes)
            {
                const int iz = static_cast<int>(node / plane);
                const core::Index rem = node - static_cast<core::Index>(iz) * plane;
                const int iy = static_cast<int>(rem / nx);
                const int ix = static_cast<int>(rem - static_cast<core::Index>(iy) * nx);
                min_x = std::min(min_x, ix);
                min_y_coord = std::min(min_y_coord, iy);
                min_z = std::min(min_z, iz);
                max_x = std::max(max_x, ix);
                max_y_coord = std::max(max_y_coord, iy);
                max_z = std::max(max_z, iz);
            }
            partition.brick_origin_x = min_x;
            partition.brick_origin_y = min_y_coord;
            partition.brick_origin_z = min_z;
            limit_x = max_x + 1;
            limit_y = max_y_coord + 1;
            limit_z = max_z + 1;
        }
        else
        {
            partition.brick_origin_x = 0;
            partition.brick_origin_y = 0;
            partition.brick_origin_z = 0;
        }
        for (int z0 = partition.brick_origin_z; z0 < limit_z; z0 += step_z)
        {
            const int z1 = std::min(z0 + step_z, limit_z);
            for (int y0 = partition.brick_origin_y; y0 < limit_y; y0 += PdfStreamPartition::kBrickY)
            {
                const int y1 = std::min(y0 + PdfStreamPartition::kBrickY, limit_y);
                if (y1 - y0 < min_y)
                    continue;
                for (int x0 = partition.brick_origin_x; x0 < limit_x;
                     x0 += PdfStreamPartition::kBrickX)
                {
                    const int x1 = std::min(x0 + PdfStreamPartition::kBrickX, limit_x);
                    if (x1 - x0 < 4)
                        continue;
                    bool all_deep = true;
                    for (int iz = z0; iz < z1 && all_deep; ++iz)
                    {
                        const core::Index z_base = static_cast<core::Index>(iz) * ny * nx;
                        for (int iy = y0; iy < y1 && all_deep; ++iy)
                        {
                            const core::Index row_base = z_base + static_cast<core::Index>(iy) * nx;
                            for (int ix = x0; ix < x1; ++ix)
                            {
                                if (!partition.is_deep_inner_node(row_base +
                                                                  static_cast<core::Index>(ix)))
                                {
                                    all_deep = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (!all_deep)
                        continue;
                    partition.full_deep_bricks.push_back(PdfBrick{x0, x1, y0, y1, z0, z1});
                    for (int iz = z0; iz < z1; ++iz)
                    {
                        const core::Index z_base = static_cast<core::Index>(iz) * ny * nx;
                        for (int iy = y0; iy < y1; ++iy)
                        {
                            const core::Index row_base = z_base + static_cast<core::Index>(iy) * nx;
                            for (int ix = x0; ix < x1; ++ix)
                            {
                                const core::Index node = row_base + static_cast<core::Index>(ix);
                                partition.full_brick_bits[node >> 6] |= 1ULL << (node & 63);
                            }
                        }
                    }
                }
            }
        }

        // Collect deep-inner nodes outside full bricks for the scalar/SIMD tail pass.
        std::vector<core::Index> non_brick_deep;
        for (core::Index node : partition.deep_inner_nodes)
        {
            if (!partition.is_in_full_brick(node))
                non_brick_deep.push_back(node);
        }
        partition.non_brick_deep_inner_runs = build_contiguous_runs(non_brick_deep, nx);

        // Strictly interior cells of a full brick never own a cross-brick link,
        // so the cross-brick swap pass skips them entirely.
        const core::Index plane = nx * ny;
        for (core::Index node : partition.inner_nodes)
        {
            if (partition.is_in_full_brick(node))
            {
                const int iz = static_cast<int>(node / plane);
                const core::Index rem = node - static_cast<core::Index>(iz) * plane;
                const int iy = static_cast<int>(rem / nx);
                const int ix = static_cast<int>(rem - static_cast<core::Index>(iy) * nx);
                const int bx0 = partition.brick_origin_x +
                                ((ix - partition.brick_origin_x) / PdfStreamPartition::kBrickX) *
                                    PdfStreamPartition::kBrickX;
                const int bx1 = std::min(bx0 + PdfStreamPartition::kBrickX, limit_x);
                const int by0 = partition.brick_origin_y +
                                ((iy - partition.brick_origin_y) / PdfStreamPartition::kBrickY) *
                                    PdfStreamPartition::kBrickY;
                const int by1 = std::min(by0 + PdfStreamPartition::kBrickY, limit_y);
                const int bz0 =
                    partition.brick_origin_z + ((iz - partition.brick_origin_z) / step_z) * step_z;
                const int bz1 = std::min(bz0 + step_z, limit_z);
                const bool interior_x = ix > bx0 && ix + 1 < bx1;
                const bool interior_y = iy > by0 && iy + 1 < by1;
                const bool interior_z = (step_z == 1) || (iz > bz0 && iz + 1 < bz1);
                if (interior_x && interior_y && interior_z)
                    continue;
            }
            partition.non_interior_inner_nodes.push_back(node);
        }

        // Deep-inner nodes have only InnerSwap links, so RemainingEdges only
        // needs to inspect nodes outside deep_inner.
        for (core::Index node = 0; node < partition.num_nodes; ++node)
        {
            if (!partition.is_deep_inner_node(node))
                partition.remaining_edge_nodes.push_back(node);
        }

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

        if (split_phases && partition->remaining_edge_nodes.size() < nx * ny * nz)
        {
            const core::Index rem_count =
                static_cast<core::Index>(partition->remaining_edge_nodes.size());
            if (rem_count == 0)
                return;
            constexpr core::Index kChunk = 256;
            const core::Index chunks = (rem_count + kChunk - 1) / kChunk;
            const core::Index *rem_nodes = partition->remaining_edge_nodes.data();
            run_range(0, static_cast<core::Index>(pair_count) * chunks,
                      [&](core::Index task)
                      {
                          const int pair = static_cast<int>(task / chunks);
                          const core::Index chunk_begin = (task % chunks) * kChunk;
                          const core::Index chunk_end = std::min(chunk_begin + kChunk, rem_count);
                          const int q = pair_first[pair];
                          const int r = pair_second[pair];
                          core::real_t *slot_q = pdfs.slot_data(q, parity);
                          core::real_t *slot_r = pdfs.slot_data(r, parity);
                          for (core::Index i = chunk_begin; i < chunk_end; ++i)
                          {
                              const core::Index y = rem_nodes[i];
                              const auto &entry = entries[y];
                              const auto closure =
                                  static_cast<domain::LinkClosure>(entry.closure[q]);
                              if (closure == domain::LinkClosure::Closed ||
                                  closure == domain::LinkClosure::InnerSwap)
                                  continue;
                              const core::Index x = static_cast<core::Index>(entry.neighbor[q]);
                              if (closure == domain::LinkClosure::OuterSwap)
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

    /// Swap only InnerSwap edges that are NOT internal to a single full deep brick.
    /// Full-brick internal edges are swapped later inside L1/L2 cache right before
    /// colliding that brick, eliminating redundant DRAM passes.
    template <typename Lattice, typename RunRange>
    void stream_pdf_inner_cross_brick(PdfView<Lattice> &pdfs, int parity,
                                      const domain::LinkTable &links,
                                      const PdfStreamPartition &partition, RunRange &&run_range)
    {
        constexpr int Q = Lattice::Q;
        const core::Index node_count =
            static_cast<core::Index>(partition.non_interior_inner_nodes.size());
        if (node_count == 0 || links.q() != Q || links.node_count() == 0)
            return;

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

        const domain::LinkTableEntry<Q> *entries = &links.entry<Q>(0);
        constexpr core::Index kChunk = 256;
        const core::Index chunks = (node_count + kChunk - 1) / kChunk;
        const core::Index *nodes = partition.non_interior_inner_nodes.data();
        run_range(0, static_cast<core::Index>(pair_count) * chunks,
                  [&](core::Index task)
                  {
                      const int pair = static_cast<int>(task / chunks);
                      const core::Index chunk_begin = (task % chunks) * kChunk;
                      const core::Index chunk_end = std::min(chunk_begin + kChunk, node_count);
                      const int q = pair_first[pair];
                      const int r = pair_second[pair];
                      core::real_t *slot_q = pdfs.slot_data(q, parity);
                      core::real_t *slot_r = pdfs.slot_data(r, parity);
                      for (core::Index i = chunk_begin; i < chunk_end; ++i)
                      {
                          const core::Index y = nodes[i];
                          const auto &entry = entries[y];
                          if (entry.closure[q] !=
                              static_cast<std::uint8_t>(domain::LinkClosure::InnerSwap))
                              continue;
                          const core::Index x = static_cast<core::Index>(entry.neighbor[q]);
                          if (partition.same_full_brick(y, x))
                              continue;
                          const core::real_t from_y = slot_q[y];
                          slot_q[y] = slot_r[x];
                          slot_r[x] = from_y;
                      }
                  });
    }

    /// Swap every opposite-pair link strictly internal to a full deep brick.
    ///
    /// Both endpoints lie inside the brick's owned box, so no link-table lookup,
    /// wrap calculation or bounds check is required.
    template <typename Lattice>
    void stream_pdf_brick_internal(PdfView<Lattice> &pdfs, int parity, const PdfBrick &brick)
    {
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        const core::Index nx = pdfs.nx();
        const core::Index ny = pdfs.ny();
        const std::ptrdiff_t stride_y = static_cast<std::ptrdiff_t>(nx);
        const std::ptrdiff_t stride_z = static_cast<std::ptrdiff_t>(nx * ny);

        for (int q = 1; q < Q; ++q)
        {
            const int r = Lattice::opp_at(q);
            if (q >= r)
                continue;
            const int cx = Lattice::c_at(q, 0);
            const int cy = D > 1 ? Lattice::c_at(q, 1) : 0;
            const int cz = D > 2 ? Lattice::c_at(q, 2) : 0;

            const int start_x = cx < 0 ? brick.x0 - cx : brick.x0;
            const int end_x = cx > 0 ? brick.x1 - cx : brick.x1;
            const int start_y = cy < 0 ? brick.y0 - cy : brick.y0;
            const int end_y = cy > 0 ? brick.y1 - cy : brick.y1;
            const int start_z = cz < 0 ? brick.z0 - cz : brick.z0;
            const int end_z = cz > 0 ? brick.z1 - cz : brick.z1;

            const std::ptrdiff_t offset = static_cast<std::ptrdiff_t>(cx) +
                                          static_cast<std::ptrdiff_t>(cy) * stride_y +
                                          static_cast<std::ptrdiff_t>(cz) * stride_z;
            core::real_t *slot_q = pdfs.slot_data(q, parity);
            core::real_t *slot_r = pdfs.slot_data(r, parity) + offset;

            for (int iz = start_z; iz < end_z; ++iz)
            {
                const core::Index z_base = static_cast<core::Index>(iz) * nx * ny;
                for (int iy = start_y; iy < end_y; ++iy)
                {
                    const core::Index row_base = z_base + static_cast<core::Index>(iy) * nx;
                    core::real_t *ptr_q = slot_q + row_base;
                    core::real_t *ptr_r = slot_r + row_base;
                    for (int ix = start_x; ix < end_x; ++ix)
                    {
                        const core::real_t from_y = ptr_q[ix];
                        ptr_q[ix] = ptr_r[ix];
                        ptr_r[ix] = from_y;
                    }
                }
            }
        }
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
