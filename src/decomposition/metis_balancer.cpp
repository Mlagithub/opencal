// ============================================================================
//  metis_balancer.cpp — weighted dual-graph block-to-rank assignment
// ============================================================================
//
//  The dual graph has one vertex per block, weighted by the per-block work
//  estimate, and one undirected edge per neighbouring block pair, weighted by
//  the number of shared face, edge, and corner nodes.  METIS minimises the
//  total weight of edges crossing rank boundaries; the built-in heuristic
//  keeps the same graph and balance target when METIS is not compiled in.
//  Vertex order is sorted by global block id, rank labels are canonicalised
//  by the smallest block id in each rank, and per-rank block lists are sorted
//  so the same input always yields the same assignment.

#include <OpenCAL/decomposition/metis_balancer.hpp>

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/io/logger.hpp>

#ifdef OPENCAL_USE_METIS
#include <metis.h>

// The library and this translation unit must agree on the index and real
// widths.  IDXTYPEWIDTH and REALTYPEWIDTH are public definitions of the metis
// target, so a mismatch here means a foreign metis.h was picked up and every
// call would read its argument arrays with the wrong element stride.
static_assert(sizeof(idx_t) == IDXTYPEWIDTH / 8, "METIS idx_t width disagrees with IDXTYPEWIDTH");
static_assert(sizeof(real_t) == REALTYPEWIDTH / 8,
              "METIS real_t width disagrees with REALTYPEWIDTH");
#endif

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencal::decomposition
{
    namespace
    {

        // Saturating arithmetic keeps interface-volume sums representable even when
        // synthetic blocks have very large inner extents.
        core::Index saturating_add(core::Index left, core::Index right)
        {
            const core::Index maximum = std::numeric_limits<core::Index>::max();
            if (left > maximum - right)
                return maximum;
            return left + right;
        }

        core::Index saturating_mul(core::Index left, core::Index right)
        {
            const core::Index maximum = std::numeric_limits<core::Index>::max();
            if (left != 0 && right > maximum / left)
                return maximum;
            return left * right;
        }

        struct DualGraph
        {
            // Vertices are sorted by global block id so the CSR layout and every
            // tie-break are independent of forest storage order.
            std::vector<core::Index> block_ids;
            std::vector<core::Index> vertex_weights;
            std::vector<core::Index> offsets;
            std::vector<core::Index> neighbors;
            std::vector<core::Index> edge_weights;
        };

        core::Index axis_inner_extent(const domain::BlockDomain &block, int axis)
        {
            switch (axis)
            {
            case 0:
                return block.inner_x_end() - block.inner_x_begin();
            case 1:
                return block.inner_y_end() - block.inner_y_begin();
            default:
                return block.inner_z_end() - block.inner_z_begin();
            }
        }

        // A lattice direction exchanges one node layer along every non-zero axis and
        // spans the full inner extent along every zero axis.  Face, edge, and corner
        // neighbours therefore all use the same product rule.
        core::Index interface_node_count(const domain::BlockDomain &first,
                                         const domain::BlockDomain &second,
                                         const core::LatticeIndex &direction_offset)
        {
            const core::Index first_extents[3] = {axis_inner_extent(first, 0),
                                                  axis_inner_extent(first, 1),
                                                  axis_inner_extent(first, 2)};
            const core::Index second_extents[3] = {axis_inner_extent(second, 0),
                                                   axis_inner_extent(second, 1),
                                                   axis_inner_extent(second, 2)};
            const int offsets[3] = {direction_offset.x, direction_offset.y, direction_offset.z};

            core::Index count = 1;
            for (int axis = 0; axis < 3; ++axis)
            {
                if (offsets[axis] != 0)
                    continue;
                const core::Index shared_extent =
                    std::min(first_extents[axis], second_extents[axis]);
                count = saturating_mul(count, shared_extent);
            }
            return count;
        }

        DualGraph build_dual_graph(const domain::BlockForest &forest, const BlockWeights &weights)
        {
            const auto &blocks = forest.blocks();
            const std::size_t block_count = blocks.size();

            struct VertexEntry
            {
                core::Index block_id;
                std::size_t forest_index;
            };
            std::vector<VertexEntry> entries;
            entries.reserve(block_count);
            for (std::size_t index = 0; index < block_count; ++index)
                entries.push_back({blocks[index]->block_id(), index});
            std::sort(entries.begin(), entries.end(),
                      [](const VertexEntry &left, const VertexEntry &right)
                      {
                          if (left.block_id != right.block_id)
                              return left.block_id < right.block_id;
                          return left.forest_index < right.forest_index;
                      });

            DualGraph graph;
            graph.block_ids.reserve(block_count);
            graph.vertex_weights.reserve(block_count);
            std::unordered_map<core::Index, std::size_t> vertex_of_block;
            vertex_of_block.reserve(block_count * 2 + 1);

            core::Index total_weight = 0;
            for (std::size_t vertex = 0; vertex < block_count; ++vertex)
            {
                const VertexEntry &entry = entries[vertex];
                graph.block_ids.push_back(entry.block_id);
                vertex_of_block.emplace(entry.block_id, vertex);
                const core::Index weight =
                    weights.empty() ? core::Index(1) : weights[entry.forest_index];
                graph.vertex_weights.push_back(weight);
                total_weight = saturating_add(total_weight, weight);
            }

            // METIS and the greedy balancer both need positive total weight.  An
            // all-zero estimate carries no work information, so fall back to unit
            // weights instead of producing a degenerate target.
            if (total_weight == 0 && block_count > 0)
            {
                std::fill(graph.vertex_weights.begin(), graph.vertex_weights.end(), core::Index(1));
            }

            // Aliased lattice directions (for example diagonal D3Q27 directions in a
            // 1D or 2D decomposition) reach the same block interface.  Projecting the
            // offset onto axes that actually have halo layers collapses those aliases
            // to one geometric contact so each face, edge, or corner is counted once.
            using ContactKey = std::tuple<std::size_t, std::size_t, int, int, int>;
            std::map<ContactKey, core::Index> contact_map;
            const int direction_count = lattice_q(LatticeTag::D3Q27);
            for (std::size_t vertex = 0; vertex < block_count; ++vertex)
            {
                const domain::BlockDomain &block = *blocks[entries[vertex].forest_index];
                for (int direction = 0; direction < direction_count; ++direction)
                {
                    const core::LatticeIndex direction_offset =
                        lattice_offset(LatticeTag::D3Q27, direction);
                    if (direction_offset.x == 0 && direction_offset.y == 0 &&
                        direction_offset.z == 0)
                    {
                        continue;
                    }

                    const core::Index neighbor_block_id =
                        forest.get_neighbor_block(block.block_id(), direction);
                    if (neighbor_block_id == static_cast<core::Index>(-1) ||
                        neighbor_block_id == block.block_id())
                    {
                        continue;
                    }
                    const auto found = vertex_of_block.find(neighbor_block_id);
                    if (found == vertex_of_block.end())
                        continue;

                    const std::size_t neighbor = found->second;
                    // BlockForest stores both directions of every contact.  Counting
                    // only from the smaller vertex index keeps each directional
                    // interface once; periodic domains can still contribute two
                    // interfaces between the same pair of blocks.
                    if (vertex >= neighbor)
                        continue;

                    const core::LatticeIndex contact_offset{
                        block.halo_x() > 0 ? direction_offset.x : 0,
                        block.halo_y() > 0 ? direction_offset.y : 0,
                        block.halo_z() > 0 ? direction_offset.z : 0};
                    if (contact_offset.x == 0 && contact_offset.y == 0 && contact_offset.z == 0)
                        continue;

                    const domain::BlockDomain &neighbor_block =
                        *blocks[entries[neighbor].forest_index];
                    const core::Index shared_nodes =
                        interface_node_count(block, neighbor_block, contact_offset);
                    const ContactKey key(vertex, neighbor, contact_offset.x, contact_offset.y,
                                         contact_offset.z);
                    contact_map.emplace(key, shared_nodes);
                }
            }

            std::map<std::pair<std::size_t, std::size_t>, core::Index> edge_map;
            for (const auto &entry : contact_map)
            {
                const std::size_t first = std::get<0>(entry.first);
                const std::size_t second = std::get<1>(entry.first);
                const std::pair<std::size_t, std::size_t> edge(first, second);
                auto inserted = edge_map.emplace(edge, entry.second);
                if (!inserted.second)
                {
                    inserted.first->second = saturating_add(inserted.first->second, entry.second);
                }
            }

            std::vector<std::size_t> degrees(block_count, 0);
            for (const auto &entry : edge_map)
            {
                ++degrees[entry.first.first];
                ++degrees[entry.first.second];
            }
            graph.offsets.assign(block_count + 1, 0);
            for (std::size_t vertex = 0; vertex < block_count; ++vertex)
                graph.offsets[vertex + 1] = graph.offsets[vertex] + degrees[vertex];

            graph.neighbors.resize(graph.offsets.back());
            graph.edge_weights.resize(graph.offsets.back());
            std::vector<std::size_t> cursor = graph.offsets;
            for (const auto &entry : edge_map)
            {
                const std::size_t first = entry.first.first;
                const std::size_t second = entry.first.second;
                const core::Index edge_weight = entry.second;
                const std::size_t first_position = cursor[first]++;
                graph.neighbors[first_position] = second;
                graph.edge_weights[first_position] = edge_weight;
                const std::size_t second_position = cursor[second]++;
                graph.neighbors[second_position] = first;
                graph.edge_weights[second_position] = edge_weight;
            }
            return graph;
        }

        std::vector<int> partition_heuristic(const DualGraph &graph, int mpi_size)
        {
            const std::size_t vertex_count = graph.block_ids.size();
            std::vector<int> rank_of_vertex(vertex_count, 0);
            if (vertex_count == 0 || mpi_size <= 0)
                return rank_of_vertex;

            std::vector<std::size_t> order(vertex_count);
            std::iota(order.begin(), order.end(), std::size_t(0));
            std::sort(order.begin(), order.end(),
                      [&graph](std::size_t left, std::size_t right)
                      {
                          if (graph.vertex_weights[left] != graph.vertex_weights[right])
                              return graph.vertex_weights[left] > graph.vertex_weights[right];
                          return graph.block_ids[left] < graph.block_ids[right];
                      });

            core::Index total_weight = 0;
            for (core::Index weight : graph.vertex_weights)
                total_weight = saturating_add(total_weight, weight);

            std::vector<core::Index> rank_weights(static_cast<std::size_t>(mpi_size), 0);
            std::fill(rank_of_vertex.begin(), rank_of_vertex.end(), -1);
            const core::Index maximum = std::numeric_limits<core::Index>::max();

            for (std::size_t vertex : order)
            {
                const core::Index vertex_weight = graph.vertex_weights[vertex];
                core::Index best_overload = maximum;
                core::Index best_cut = maximum;
                core::Index best_new_weight = maximum;
                int best_rank = 0;

                for (int rank = 0; rank < mpi_size; ++rank)
                {
                    const std::size_t rank_index = static_cast<std::size_t>(rank);
                    const core::Index new_weight =
                        saturating_add(rank_weights[rank_index], vertex_weight);
                    const core::Index scaled_weight =
                        saturating_mul(new_weight, static_cast<core::Index>(mpi_size));
                    const core::Index overload =
                        scaled_weight > total_weight ? scaled_weight - total_weight : 0;

                    core::Index cut_addition = 0;
                    for (core::Index position = graph.offsets[vertex];
                         position < graph.offsets[vertex + 1]; ++position)
                    {
                        const std::size_t neighbor = graph.neighbors[position];
                        const int neighbor_rank = rank_of_vertex[neighbor];
                        if (neighbor_rank >= 0 && neighbor_rank != rank)
                        {
                            cut_addition =
                                saturating_add(cut_addition, graph.edge_weights[position]);
                        }
                    }

                    const bool better = overload < best_overload ||
                                        (overload == best_overload &&
                                         (cut_addition < best_cut ||
                                          (cut_addition == best_cut &&
                                           (new_weight < best_new_weight ||
                                            (new_weight == best_new_weight && rank < best_rank)))));
                    if (better)
                    {
                        best_overload = overload;
                        best_cut = cut_addition;
                        best_new_weight = new_weight;
                        best_rank = rank;
                    }
                }

                rank_of_vertex[vertex] = best_rank;
                rank_weights[static_cast<std::size_t>(best_rank)] = best_new_weight;
            }
            return rank_of_vertex;
        }

#ifdef OPENCAL_USE_METIS
        constexpr idx_t kMetisSeed = 4321;

        bool partition_with_metis(const DualGraph &graph, int mpi_size,
                                  std::vector<int> &rank_of_vertex)
        {
            const std::size_t vertex_count = graph.block_ids.size();
            if (vertex_count == 0 || mpi_size <= 0)
                return false;
            if (mpi_size == 1)
            {
                rank_of_vertex.assign(vertex_count, 0);
                return true;
            }
            if (vertex_count < static_cast<std::size_t>(mpi_size))
                return false;

            const core::Index maximum_metis_index =
                static_cast<core::Index>(std::numeric_limits<idx_t>::max());
            if (static_cast<core::Index>(vertex_count) > maximum_metis_index ||
                static_cast<core::Index>(mpi_size) > maximum_metis_index)
            {
                return false;
            }
            if (graph.neighbors.size() > static_cast<std::size_t>(maximum_metis_index))
                return false;

            std::vector<idx_t> offsets(vertex_count + 1, 0);
            for (std::size_t vertex = 0; vertex <= vertex_count; ++vertex)
            {
                if (static_cast<core::Index>(graph.offsets[vertex]) > maximum_metis_index)
                    return false;
                offsets[vertex] = static_cast<idx_t>(graph.offsets[vertex]);
            }

            std::vector<idx_t> neighbors(graph.neighbors.size(), 0);
            for (std::size_t index = 0; index < graph.neighbors.size(); ++index)
            {
                if (static_cast<core::Index>(graph.neighbors[index]) > maximum_metis_index)
                    return false;
                neighbors[index] = static_cast<idx_t>(graph.neighbors[index]);
            }

            std::vector<idx_t> edge_weights(graph.edge_weights.size(), 0);
            for (std::size_t index = 0; index < graph.edge_weights.size(); ++index)
            {
                if (graph.edge_weights[index] > maximum_metis_index)
                    return false;
                edge_weights[index] = static_cast<idx_t>(graph.edge_weights[index]);
            }

            std::vector<idx_t> vertex_weights(vertex_count, 0);
            for (std::size_t vertex = 0; vertex < vertex_count; ++vertex)
            {
                if (graph.vertex_weights[vertex] > maximum_metis_index)
                    return false;
                vertex_weights[vertex] = static_cast<idx_t>(graph.vertex_weights[vertex]);
            }

            idx_t vertex_count_metis = static_cast<idx_t>(vertex_count);
            idx_t constraint_count = 1;
            idx_t part_count = static_cast<idx_t>(mpi_size);
            std::vector<idx_t> part(vertex_count, 0);
            std::vector<idx_t> options(METIS_NOPTIONS, 0);
            METIS_SetDefaultOptions(options.data());
            options[METIS_OPTION_SEED] = kMetisSeed;
            options[METIS_OPTION_NUMBERING] = 0;
            options[METIS_OPTION_OBJTYPE] = METIS_OBJTYPE_CUT;

            idx_t edge_cut = 0;
            const int status = METIS_PartGraphKway(
                &vertex_count_metis, &constraint_count, offsets.data(), neighbors.data(),
                vertex_weights.data(), nullptr, edge_weights.data(), &part_count, nullptr, nullptr,
                options.data(), &edge_cut, part.data());
            if (status != METIS_OK)
                return false;

            rank_of_vertex.resize(vertex_count);
            for (std::size_t vertex = 0; vertex < vertex_count; ++vertex)
            {
                if (part[vertex] < 0 || part[vertex] >= part_count)
                    return false;
                rank_of_vertex[vertex] = static_cast<int>(part[vertex]);
            }
            return true;
        }
#endif

        std::vector<std::vector<core::Index>> canonical_assignment(
            const DualGraph &graph, const std::vector<int> &rank_of_vertex, int mpi_size)
        {
            const std::size_t rank_count = static_cast<std::size_t>(std::max(mpi_size, 0));
            const core::Index invalid_block_id = std::numeric_limits<core::Index>::max();
            std::vector<core::Index> smallest_block_id(rank_count, invalid_block_id);
            for (std::size_t vertex = 0; vertex < graph.block_ids.size(); ++vertex)
            {
                const int rank = rank_of_vertex[vertex];
                if (rank < 0 || rank >= mpi_size)
                    continue;
                const std::size_t rank_index = static_cast<std::size_t>(rank);
                smallest_block_id[rank_index] =
                    std::min(smallest_block_id[rank_index], graph.block_ids[vertex]);
            }

            std::vector<std::size_t> rank_order(rank_count);
            std::iota(rank_order.begin(), rank_order.end(), std::size_t(0));
            std::sort(rank_order.begin(), rank_order.end(),
                      [&smallest_block_id](std::size_t left, std::size_t right)
                      {
                          if (smallest_block_id[left] != smallest_block_id[right])
                              return smallest_block_id[left] < smallest_block_id[right];
                          return left < right;
                      });
            std::vector<std::size_t> canonical_rank(rank_count, 0);
            for (std::size_t new_rank = 0; new_rank < rank_count; ++new_rank)
                canonical_rank[rank_order[new_rank]] = new_rank;

            std::vector<std::vector<core::Index>> rank_to_blocks(rank_count);
            for (std::size_t vertex = 0; vertex < graph.block_ids.size(); ++vertex)
            {
                const int rank = rank_of_vertex[vertex];
                if (rank < 0 || rank >= mpi_size)
                    continue;
                const std::size_t new_rank = canonical_rank[static_cast<std::size_t>(rank)];
                rank_to_blocks[new_rank].push_back(graph.block_ids[vertex]);
            }
            for (auto &blocks : rank_to_blocks)
                std::sort(blocks.begin(), blocks.end());
            return rank_to_blocks;
        }

        PartitionQuality evaluate_quality(const DualGraph &graph,
                                          const std::vector<int> &rank_of_vertex, int rank_count)
        {
            PartitionQuality quality;
            quality.block_count = graph.block_ids.size();
            quality.rank_count = std::max(rank_count, 0);

            for (core::Index weight : graph.vertex_weights)
                quality.total_weight = saturating_add(quality.total_weight, weight);

            std::vector<core::Index> rank_weights(static_cast<std::size_t>(quality.rank_count), 0);
            std::vector<std::size_t> rank_block_counts(static_cast<std::size_t>(quality.rank_count),
                                                       0);
            for (std::size_t vertex = 0; vertex < graph.block_ids.size(); ++vertex)
            {
                const int rank = rank_of_vertex[vertex];
                if (rank < 0 || rank >= quality.rank_count)
                    continue;
                const std::size_t rank_index = static_cast<std::size_t>(rank);
                rank_weights[rank_index] =
                    saturating_add(rank_weights[rank_index], graph.vertex_weights[vertex]);
                ++rank_block_counts[rank_index];
            }

            if (quality.rank_count > 0)
            {
                const auto weight_range =
                    std::minmax_element(rank_weights.begin(), rank_weights.end());
                quality.min_rank_weight = *weight_range.first;
                quality.max_rank_weight = *weight_range.second;
                const auto block_range =
                    std::minmax_element(rank_block_counts.begin(), rank_block_counts.end());
                quality.min_rank_block_count = *block_range.first;
                quality.max_rank_block_count = *block_range.second;
                const double mean_weight = static_cast<double>(quality.total_weight) /
                                           static_cast<double>(quality.rank_count);
                if (mean_weight > 0.0)
                {
                    quality.weight_imbalance =
                        (static_cast<double>(quality.max_rank_weight) - mean_weight) / mean_weight;
                }
            }

            for (std::size_t vertex = 0; vertex < graph.block_ids.size(); ++vertex)
            {
                const int vertex_rank = rank_of_vertex[vertex];
                for (core::Index position = graph.offsets[vertex];
                     position < graph.offsets[vertex + 1]; ++position)
                {
                    const std::size_t neighbor = graph.neighbors[position];
                    if (neighbor <= vertex)
                        continue;
                    const int neighbor_rank = rank_of_vertex[neighbor];
                    if (vertex_rank < 0 || neighbor_rank < 0 || vertex_rank == neighbor_rank)
                        continue;
                    quality.cut_edge_count += 1;
                    quality.cut_edge_weight =
                        saturating_add(quality.cut_edge_weight, graph.edge_weights[position]);
                }
            }
            return quality;
        }

        std::vector<int> rank_of_vertices_from_assignment(
            const DualGraph &graph, const std::vector<std::vector<core::Index>> &rank_to_blocks)
        {
            std::vector<int> rank_of_vertex(graph.block_ids.size(), -1);
            for (std::size_t rank = 0; rank < rank_to_blocks.size(); ++rank)
            {
                for (core::Index block_id : rank_to_blocks[rank])
                {
                    const auto found =
                        std::lower_bound(graph.block_ids.begin(), graph.block_ids.end(), block_id);
                    if (found == graph.block_ids.end() || *found != block_id)
                        continue;
                    const std::size_t vertex =
                        static_cast<std::size_t>(std::distance(graph.block_ids.begin(), found));
                    rank_of_vertex[vertex] = static_cast<int>(rank);
                }
            }
            return rank_of_vertex;
        }

    } // namespace

    std::vector<std::vector<core::Index>> MetisBalancer::assign(const domain::BlockForest &forest,
                                                                int mpi_size,
                                                                const BlockWeights &weights) const
    {
        ASSERT_ENSURE(mpi_size > 0, InvalidArgument, "MetisBalancer",
                      "mpi_size must be positive (got " + std::to_string(mpi_size) + ")");

        const DualGraph graph = build_dual_graph(forest, weights);
        const std::size_t rank_count = static_cast<std::size_t>(mpi_size);
        if (graph.block_ids.empty())
            return std::vector<std::vector<core::Index>>(rank_count);

        std::vector<int> rank_of_vertex;
        bool used_metis = false;
#ifdef OPENCAL_USE_METIS
        used_metis = partition_with_metis(graph, mpi_size, rank_of_vertex);
#endif
        if (!used_metis)
            rank_of_vertex = partition_heuristic(graph, mpi_size);

        auto rank_to_blocks = canonical_assignment(graph, rank_of_vertex, mpi_size);
        PartitionQuality quality = evaluate_quality(graph, rank_of_vertex, mpi_size);
        quality.used_metis = used_metis;
        OPENCAL_INFO("MetisBalancer: backend=", used_metis ? "METIS" : "heuristic",
                     " blocks=", quality.block_count, " ranks=", mpi_size,
                     " cut_edges=", quality.cut_edge_count, " cut_weight=", quality.cut_edge_weight,
                     " weight_imbalance=", quality.weight_imbalance);
        return rank_to_blocks;
    }

    std::vector<std::vector<core::Index>> MetisBalancer::assign_heuristic(
        const domain::BlockForest &forest, int mpi_size, const BlockWeights &weights) const
    {
        ASSERT_ENSURE(mpi_size > 0, InvalidArgument, "MetisBalancer",
                      "mpi_size must be positive (got " + std::to_string(mpi_size) + ")");

        const DualGraph graph = build_dual_graph(forest, weights);
        const std::size_t rank_count = static_cast<std::size_t>(mpi_size);
        if (graph.block_ids.empty())
            return std::vector<std::vector<core::Index>>(rank_count);

        const std::vector<int> rank_of_vertex = partition_heuristic(graph, mpi_size);
        return canonical_assignment(graph, rank_of_vertex, mpi_size);
    }

    PartitionQuality MetisBalancer::measure_quality(
        const domain::BlockForest &forest,
        const std::vector<std::vector<core::Index>> &rank_to_blocks,
        const BlockWeights &weights) const
    {
        const DualGraph graph = build_dual_graph(forest, weights);
        const std::vector<int> rank_of_vertex =
            rank_of_vertices_from_assignment(graph, rank_to_blocks);
        return evaluate_quality(graph, rank_of_vertex, static_cast<int>(rank_to_blocks.size()));
    }

} // namespace opencal::decomposition
