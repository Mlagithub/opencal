// ============================================================================
//  block_halo_plan.cpp — merged halo exchange plan construction
// ============================================================================

#include <OpenCAL/communication/block_halo_plan.hpp>

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <algorithm>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencal::communication
{
    namespace
    {
        using DirectionalHalo = MpiBlockInfo::DirectionalHalo;

        std::vector<std::pair<int, const DirectionalHalo *>> sorted_halos(
            const std::unordered_map<int, DirectionalHalo> &halos)
        {
            std::vector<std::pair<int, const DirectionalHalo *>> ordered;
            ordered.reserve(halos.size());
            for (const auto &[direction, halo] : halos)
                ordered.emplace_back(direction, &halo);
            std::sort(ordered.begin(), ordered.end(),
                      [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
            return ordered;
        }

        core::LatticeIndex active_flow(const domain::BlockDomain &block, LatticeTag lattice_tag,
                                       int direction)
        {
            core::LatticeIndex flow = lattice_offset(lattice_tag, direction);
            if (block.halo_x() <= 0)
                flow.x = 0;
            if (block.halo_y() <= 0)
                flow.y = 0;
            if (block.halo_z() <= 0)
                flow.z = 0;
            return flow;
        }

        bool is_power_of_two(core::Index value)
        {
            return value > 0 && (value & (value - 1)) == 0;
        }

        /// Refinement ratios are accepted when each side is a power of two and
        /// at least one side is one, i.e. the resolution ratio is 2^k, 2^-k or
        /// 1.  The uniform 1:1 exchange remains the common case.
        void validate_refinement_ratios(const std::vector<MpiBlockInfo> &infos)
        {
            for (const auto &info : infos)
            {
                auto validate_ratio = [&](const auto &entry)
                {
                    const auto &halo = entry.second;
                    const bool ratio_ok =
                        is_power_of_two(halo.resolution_ratio) &&
                        is_power_of_two(halo.resolution_denom) &&
                        (halo.resolution_ratio == 1 || halo.resolution_denom == 1);
                    ASSERT_ENSURE(ratio_ok, ConfigValidationFailed, "BlockHaloPlan",
                                  "block " + std::to_string(info.block.block_id()) + " direction " +
                                      std::to_string(entry.first) + " declares resolution ratio " +
                                      std::to_string(halo.resolution_ratio) + ":" +
                                      std::to_string(halo.resolution_denom) +
                                      "; only power-of-two refinement ratios are supported");
                };
                for (const auto &entry : info.communication_halos)
                    validate_ratio(entry);
                for (const auto &entry : info.local_halos)
                    validate_ratio(entry);
            }
        }

        void validate_halo_nodes(const domain::BlockDomain &send_block,
                                 const domain::BlockDomain &recv_block,
                                 const std::vector<core::Index> &send_nodes,
                                 const std::vector<core::Index> &recv_nodes,
                                 domain::BlockId send_block_id, domain::BlockId recv_block_id,
                                 domain::BlockId neighbor_block, int direction)
        {
            if (send_nodes.size() != recv_nodes.size())
                ASSERT_ENSURE(false, ConfigValidationFailed, "BlockHaloPlan",
                              "block " + std::to_string(recv_block_id.value()) + " direction " +
                                  std::to_string(direction) + " to block " +
                                  std::to_string(neighbor_block.value()) + " has " +
                                  std::to_string(send_nodes.size()) + " send nodes but " +
                                  std::to_string(recv_nodes.size()) + " receive nodes");
            for (const core::Index node : send_nodes)
                if (node >= send_block.total_nodes())
                    ASSERT_ENSURE(false, ConfigValidationFailed, "BlockHaloPlan",
                                  "send node " + std::to_string(node) + " is outside block " +
                                      std::to_string(send_block_id.value()));
            for (const core::Index node : recv_nodes)
                if (node >= recv_block.total_nodes())
                    ASSERT_ENSURE(false, ConfigValidationFailed, "BlockHaloPlan",
                                  "receive node " + std::to_string(node) + " is outside block " +
                                      std::to_string(recv_block_id.value()));
        }

        struct TopologyRawHalo
        {
            int direction = 0;
            domain::BlockId neighbor_block{};
            int neighbor_rank = -1;
            std::vector<core::Index> send_nodes;
            std::vector<core::Index> recv_nodes;
            core::LatticeIndex flow{};
        };

    } // namespace

    class BlockHaloPlanBuilder
    {
      public:
        static void add_cross_rank_patch(BlockHaloPlan &plan, BlockHaloPatch patch)
        {
            plan.cross_rank_patches_.push_back(std::move(patch));
        }

        static void add_local_patch(BlockHaloPlan &plan, BlockHaloPatch patch)
        {
            plan.local_copy_patches_.push_back(std::move(patch));
        }

        static void count_deduplicated(BlockHaloPlan &plan)
        {
            ++plan.deduplicated_directions_;
        }

        static void count_skipped_self(BlockHaloPlan &plan)
        {
            ++plan.skipped_self_halos_;
        }

        static void set_local_block_ids(BlockHaloPlan &plan, std::vector<domain::BlockId> ids)
        {
            plan.local_block_ids_ = std::move(ids);
        }

        static const std::vector<BlockHaloPatch> &cross_rank_patches(const BlockHaloPlan &plan)
        {
            return plan.cross_rank_patches_;
        }

        static std::vector<BlockHaloPatch> &mutable_cross_rank_patches(BlockHaloPlan &plan)
        {
            return plan.cross_rank_patches_;
        }

        static std::vector<BlockHaloPatch> &mutable_local_patches(BlockHaloPlan &plan)
        {
            return plan.local_copy_patches_;
        }
    };

    void append_halo_face_nodes(const domain::BlockDomain &block, LatticeTag lattice_tag,
                                int direction, std::vector<core::Index> &send_nodes,
                                std::vector<core::Index> &recv_nodes)
    {
        append_halo_face_nodes(block, lattice_tag, direction, send_nodes, recv_nodes,
                               lattice_offset(lattice_tag, direction));
    }

    void append_halo_face_nodes(const domain::BlockDomain &block, LatticeTag lattice_tag,
                                int direction, std::vector<core::Index> &send_nodes,
                                std::vector<core::Index> &recv_nodes,
                                const core::LatticeIndex &active_delta)
    {
        (void)lattice_tag;
        (void)direction;
        const core::LatticeIndex delta = active_delta;
        if (delta.x == 0 && delta.y == 0 && delta.z == 0)
            return;

        const domain::GridGeometry memory_grid(block.nx(), block.ny(), block.nz());
        const auto extent = block.face_extent(delta);

        const core::Index face_nodes = extent.send_box.volume();
        send_nodes.reserve(send_nodes.size() + face_nodes);
        recv_nodes.reserve(recv_nodes.size() + face_nodes);

        for (int cell_z = extent.send_box.lo.z; cell_z < extent.send_box.hi.z; ++cell_z)
            for (int cell_y = extent.send_box.lo.y; cell_y < extent.send_box.hi.y; ++cell_y)
                for (int cell_x = extent.send_box.lo.x; cell_x < extent.send_box.hi.x; ++cell_x)
                    send_nodes.push_back(
                        memory_grid.flat_index(core::LatticeIndex{cell_x, cell_y, cell_z}));

        for (int cell_z = extent.recv_box.lo.z; cell_z < extent.recv_box.hi.z; ++cell_z)
            for (int cell_y = extent.recv_box.lo.y; cell_y < extent.recv_box.hi.y; ++cell_y)
                for (int cell_x = extent.recv_box.lo.x; cell_x < extent.recv_box.hi.x; ++cell_x)
                    recv_nodes.push_back(
                        memory_grid.flat_index(core::LatticeIndex{cell_x, cell_y, cell_z}));
    }

    BlockHaloPlan BlockHaloPlan::from_block_infos(const std::vector<MpiBlockInfo> &infos)
    {
        validate_refinement_ratios(infos);

        BlockHaloPlan plan;
        std::vector<domain::BlockId> local_ids;
        local_ids.reserve(infos.size());
        std::unordered_map<domain::BlockId, std::size_t, domain::BlockIdHash> id_to_local;
        id_to_local.reserve(infos.size());
        for (std::size_t local_index = 0; local_index < infos.size(); ++local_index)
        {
            const domain::BlockId block_id =
                domain::BlockId::from_index(infos[local_index].block_id());
            ASSERT_ENSURE(id_to_local.emplace(block_id, local_index).second, ConfigValidationFailed,
                          "BlockHaloPlan",
                          "duplicate local block id " + std::to_string(block_id.value()));
            local_ids.push_back(block_id);
        }
        BlockHaloPlanBuilder::set_local_block_ids(plan, std::move(local_ids));

        for (std::size_t local_index = 0; local_index < infos.size(); ++local_index)
        {
            const MpiBlockInfo &info = infos[local_index];
            const domain::BlockId local_id = plan.local_block_ids()[local_index];

            for (const auto &[direction, halo] : sorted_halos(info.communication_halos))
            {
                if (halo->neighbor_rank < 0)
                    continue;
                if (halo->neighbor_block == local_id)
                {
                    BlockHaloPlanBuilder::count_skipped_self(plan);
                    continue;
                }
                validate_halo_nodes(info.block, info.block, halo->send_nodes, halo->recv_nodes,
                                    local_id, local_id, halo->neighbor_block, direction);
                if (halo->send_nodes.empty())
                    continue;

                auto existing =
                    std::find_if(plan.cross_rank_patches().begin(), plan.cross_rank_patches().end(),
                                 [&](const BlockHaloPatch &patch)
                                 {
                                     return patch.local == false &&
                                            patch.source_block == local_index &&
                                            patch.destination_block == local_index &&
                                            patch.neighbor_block == halo->neighbor_block &&
                                            patch.neighbor_rank == halo->neighbor_rank &&
                                            patch.source_nodes == halo->send_nodes &&
                                            patch.destination_nodes == halo->recv_nodes;
                                 });
                if (existing != plan.cross_rank_patches().end())
                {
                    const auto position = existing - plan.cross_rank_patches().begin();
                    BlockHaloPlanBuilder::mutable_cross_rank_patches(
                        plan)[static_cast<std::size_t>(position)]
                        .directions.push_back(direction);
                    ++plan.deduplicated_directions_;
                    continue;
                }
                BlockHaloPatch patch;
                patch.source_block = local_index;
                patch.destination_block = local_index;
                patch.neighbor_block = halo->neighbor_block;
                patch.neighbor_rank = halo->neighbor_rank;
                patch.local = false;
                patch.directions.push_back(direction);
                patch.source_nodes = halo->send_nodes;
                patch.destination_nodes = halo->recv_nodes;
                patch.flow = active_flow(info.block, info.lattice_tag, direction);
                BlockHaloPlanBuilder::add_cross_rank_patch(plan, std::move(patch));
            }

            for (const auto &[direction, halo] : sorted_halos(info.local_halos))
            {
                if (halo->neighbor_block == local_id)
                {
                    BlockHaloPlanBuilder::count_skipped_self(plan);
                    continue;
                }
                const auto source_it = id_to_local.find(halo->neighbor_block);
                if (source_it == id_to_local.end())
                    ASSERT_ENSURE(false, ConfigValidationFailed, "BlockHaloPlan",
                                  "local halo of block " + std::to_string(info.block.block_id()) +
                                      " points at block " +
                                      std::to_string(halo->neighbor_block.value()) +
                                      " which this rank does not own");
                const std::size_t source_index = source_it->second;
                const MpiBlockInfo &source_info = infos[source_index];
                const DirectionalHalo *reverse =
                    source_info.find_reverse_local_halo(info.lattice_tag, local_id, direction);
                if (reverse == nullptr)
                    ASSERT_ENSURE(false, ConfigValidationFailed, "BlockHaloPlan",
                                  "local halo of block " + std::to_string(info.block.block_id()) +
                                      " direction " + std::to_string(direction) +
                                      " has no mirrored direction on block " +
                                      std::to_string(halo->neighbor_block.value()));
                validate_halo_nodes(source_info.block, info.block, reverse->send_nodes,
                                    halo->recv_nodes, plan.local_block_ids()[source_index],
                                    local_id, halo->neighbor_block, direction);
                if (halo->recv_nodes.empty())
                    continue;

                auto existing =
                    std::find_if(plan.local_copy_patches().begin(), plan.local_copy_patches().end(),
                                 [&](const BlockHaloPatch &patch)
                                 {
                                     return patch.source_block == source_index &&
                                            patch.destination_block == local_index &&
                                            patch.source_nodes == reverse->send_nodes &&
                                            patch.destination_nodes == halo->recv_nodes;
                                 });
                if (existing != plan.local_copy_patches().end())
                {
                    const auto position = existing - plan.local_copy_patches().begin();
                    BlockHaloPlanBuilder::mutable_local_patches(
                        plan)[static_cast<std::size_t>(position)]
                        .directions.push_back(direction);
                    ++plan.deduplicated_directions_;
                    continue;
                }
                BlockHaloPatch patch;
                patch.source_block = source_index;
                patch.destination_block = local_index;
                patch.neighbor_block = halo->neighbor_block;
                patch.neighbor_rank = halo->neighbor_rank;
                patch.local = true;
                patch.directions.push_back(direction);
                patch.source_nodes = reverse->send_nodes;
                patch.destination_nodes = halo->recv_nodes;
                BlockHaloPlanBuilder::add_local_patch(plan, std::move(patch));
            }
        }
        return plan;
    }

    BlockHaloPlan BlockHaloPlan::from_topology(const domain::DecompositionTopology &topology,
                                               LatticeTag lattice_tag)
    {
        BlockHaloPlan plan;
        const std::size_t local_count = topology.local_block_count();
        std::vector<domain::BlockId> local_ids;
        local_ids.reserve(local_count);
        std::unordered_map<domain::BlockId, std::size_t, domain::BlockIdHash> id_to_local;
        id_to_local.reserve(local_count);
        for (std::size_t local_index = 0; local_index < local_count; ++local_index)
        {
            const domain::BlockDomain &block = topology.local_block(local_index).block();
            const domain::BlockId block_id = domain::BlockId::from_index(block.block_id());
            ASSERT_ENSURE(id_to_local.emplace(block_id, local_index).second, ConfigValidationFailed,
                          "BlockHaloPlan",
                          "duplicate local block id " + std::to_string(block_id.value()));
            local_ids.push_back(block_id);
        }
        BlockHaloPlanBuilder::set_local_block_ids(plan, std::move(local_ids));

        std::vector<std::vector<TopologyRawHalo>> raw_halos(local_count);
        const domain::GridGeometry &grid = topology.grid();
        const core::LatticeBox &global_box = grid.box();
        const int direction_count = lattice_q(lattice_tag);

        for (std::size_t local_index = 0; local_index < local_count; ++local_index)
        {
            const domain::BlockDomain &block = topology.local_block(local_index).block();
            const domain::BlockId local_id = plan.local_block_ids()[local_index];
            const auto global_position = topology.global_index_of(local_id);
            ASSERT_ENSURE(global_position.has_value(), ConfigValidationFailed, "BlockHaloPlan",
                          "local block " + std::to_string(local_id.value()) +
                              " is missing from the global block set");
            const int local_owner_rank = topology.global_owner_rank(*global_position);
            (void)local_owner_rank;

            for (int direction = 0; direction < direction_count; ++direction)
            {
                const core::LatticeIndex delta = lattice_offset(lattice_tag, direction);
                if (delta.x == 0 && delta.y == 0 && delta.z == 0)
                    continue;
                const bool crosses =
                    (block.halo_x() > 0 && delta.x != 0) || (block.halo_y() > 0 && delta.y != 0) ||
                    (block.halo_z() > 0 && delta.z != 0) || (block.per_x() && delta.x != 0) ||
                    (block.per_y() && delta.y != 0) || (block.per_z() && delta.z != 0);
                if (!crosses)
                    continue;

                const int offsets[3] = {delta.x, delta.y, delta.z};
                const int halos[3] = {block.halo_x(), block.halo_y(), block.halo_z()};
                const core::Index inner_begin[3] = {block.inner_x_begin(), block.inner_y_begin(),
                                                    block.inner_z_begin()};
                const core::Index inner_end[3] = {block.inner_x_end(), block.inner_y_end(),
                                                  block.inner_z_end()};
                const core::Index origins[3] = {block.off_x(), block.off_y(), block.off_z()};
                int coordinates[3] = {static_cast<int>(block.off_x()),
                                      static_cast<int>(block.off_y()),
                                      static_cast<int>(block.off_z())};
                for (int axis = 0; axis < 3; ++axis)
                {
                    if (halos[axis] <= 0 || offsets[axis] == 0)
                        continue;
                    const int local_cell = offsets[axis] > 0 ? static_cast<int>(inner_end[axis]) - 1
                                                             : static_cast<int>(inner_begin[axis]);
                    int coordinate =
                        static_cast<int>(origins[axis]) + local_cell - halos[axis] + offsets[axis];
                    if (grid.periodic(axis))
                        coordinate = grid.wrap(axis, coordinate);
                    coordinates[axis] = coordinate;
                }
                const core::LatticeIndex neighbor_cell{coordinates[0], coordinates[1],
                                                       coordinates[2]};
                if (!global_box.contains(neighbor_cell))
                    continue;
                const auto neighbor_id = topology.owner_of(neighbor_cell);
                if (!neighbor_id.has_value())
                    continue;
                if (*neighbor_id == local_id)
                {
                    BlockHaloPlanBuilder::count_skipped_self(plan);
                    continue;
                }
                const auto neighbor_global = topology.global_index_of(*neighbor_id);
                ASSERT_ENSURE(neighbor_global.has_value(), ConfigValidationFailed, "BlockHaloPlan",
                              "neighbour block " + std::to_string(neighbor_id->value()) +
                                  " is missing from the global block set");
                const domain::BlockDomain &neighbor_domain =
                    topology.global_block(*neighbor_global);
                const int level_gap = neighbor_domain.level() - block.level();
                ASSERT_ENSURE(level_gap >= -30 && level_gap <= 30, ConfigValidationFailed,
                              "BlockHaloPlan",
                              "block " + std::to_string(local_id.value()) +
                                  " declares an unsupported refinement level gap of " +
                                  std::to_string(level_gap) + " from neighbour block " +
                                  std::to_string(neighbor_id->value()) +
                                  "; refinement ratios must be powers of two");

                std::vector<core::Index> send_nodes;
                std::vector<core::Index> recv_nodes;
                append_halo_face_nodes(block, lattice_tag, direction, send_nodes, recv_nodes);
                validate_halo_nodes(block, block, send_nodes, recv_nodes, local_id, local_id,
                                    *neighbor_id, direction);
                if (send_nodes.empty())
                    continue;
                TopologyRawHalo raw;
                raw.direction = direction;
                raw.neighbor_block = *neighbor_id;
                raw.neighbor_rank = topology.global_owner_rank(*neighbor_global);
                raw.send_nodes = std::move(send_nodes);
                raw.recv_nodes = std::move(recv_nodes);
                raw.flow = active_flow(block, lattice_tag, direction);
                raw_halos[local_index].push_back(std::move(raw));
            }
        }

        for (std::size_t local_index = 0; local_index < local_count; ++local_index)
        {
            const domain::BlockId local_id = plan.local_block_ids()[local_index];
            for (const TopologyRawHalo &raw : raw_halos[local_index])
            {
                const auto neighbor_local = id_to_local.find(raw.neighbor_block);
                if (neighbor_local == id_to_local.end())
                {
                    auto existing = std::find_if(
                        plan.cross_rank_patches().begin(), plan.cross_rank_patches().end(),
                        [&](const BlockHaloPatch &patch)
                        {
                            return patch.local == false && patch.source_block == local_index &&
                                   patch.destination_block == local_index &&
                                   patch.neighbor_block == raw.neighbor_block &&
                                   patch.neighbor_rank == raw.neighbor_rank &&
                                   patch.source_nodes == raw.send_nodes &&
                                   patch.destination_nodes == raw.recv_nodes;
                        });
                    if (existing != plan.cross_rank_patches().end())
                    {
                        const auto position = existing - plan.cross_rank_patches().begin();
                        BlockHaloPlanBuilder::mutable_cross_rank_patches(
                            plan)[static_cast<std::size_t>(position)]
                            .directions.push_back(raw.direction);
                        ++plan.deduplicated_directions_;
                        continue;
                    }
                    BlockHaloPatch patch;
                    patch.source_block = local_index;
                    patch.destination_block = local_index;
                    patch.neighbor_block = raw.neighbor_block;
                    patch.neighbor_rank = raw.neighbor_rank;
                    patch.local = false;
                    patch.directions.push_back(raw.direction);
                    patch.source_nodes = raw.send_nodes;
                    patch.destination_nodes = raw.recv_nodes;
                    patch.flow = raw.flow;
                    BlockHaloPlanBuilder::add_cross_rank_patch(plan, std::move(patch));
                    continue;
                }

                const std::size_t source_index = neighbor_local->second;
                const core::LatticeIndex forward = lattice_offset(lattice_tag, raw.direction);
                const TopologyRawHalo *reverse = nullptr;
                for (const TopologyRawHalo &candidate : raw_halos[source_index])
                {
                    if (candidate.neighbor_block != local_id)
                        continue;
                    const core::LatticeIndex candidate_offset =
                        lattice_offset(lattice_tag, candidate.direction);
                    if (candidate_offset.x == -forward.x && candidate_offset.y == -forward.y &&
                        candidate_offset.z == -forward.z)
                    {
                        reverse = &candidate;
                        break;
                    }
                }
                if (reverse == nullptr)
                    ASSERT_ENSURE(false, ConfigValidationFailed, "BlockHaloPlan",
                                  "local halo of block " + std::to_string(local_id.value()) +
                                      " direction " + std::to_string(raw.direction) +
                                      " has no mirrored direction on block " +
                                      std::to_string(raw.neighbor_block.value()));
                validate_halo_nodes(topology.local_block(source_index).block(),
                                    topology.local_block(local_index).block(), reverse->send_nodes,
                                    raw.recv_nodes, plan.local_block_ids()[source_index], local_id,
                                    raw.neighbor_block, raw.direction);
                if (raw.recv_nodes.empty())
                    continue;

                auto existing =
                    std::find_if(plan.local_copy_patches().begin(), plan.local_copy_patches().end(),
                                 [&](const BlockHaloPatch &patch)
                                 {
                                     return patch.source_block == source_index &&
                                            patch.destination_block == local_index &&
                                            patch.source_nodes == reverse->send_nodes &&
                                            patch.destination_nodes == raw.recv_nodes;
                                 });
                if (existing != plan.local_copy_patches().end())
                {
                    const auto position = existing - plan.local_copy_patches().begin();
                    BlockHaloPlanBuilder::mutable_local_patches(
                        plan)[static_cast<std::size_t>(position)]
                        .directions.push_back(raw.direction);
                    ++plan.deduplicated_directions_;
                    continue;
                }
                BlockHaloPatch patch;
                patch.source_block = source_index;
                patch.destination_block = local_index;
                patch.neighbor_block = raw.neighbor_block;
                patch.neighbor_rank = raw.neighbor_rank;
                patch.local = true;
                patch.directions.push_back(raw.direction);
                patch.source_nodes = reverse->send_nodes;
                patch.destination_nodes = raw.recv_nodes;
                BlockHaloPlanBuilder::add_local_patch(plan, std::move(patch));
            }
        }
        return plan;
    }

    void BlockHaloPlan::validate_local_ownership(
        const std::vector<MpiBlockInfo> &infos,
        const std::unordered_map<domain::BlockId, std::size_t, domain::BlockIdHash> &id_to_local)
        const
    {
        for (const BlockHaloPatch &patch : local_copy_patches_)
        {
            ASSERT_ENSURE(patch.source_block < infos.size() &&
                              patch.destination_block < infos.size(),
                          ConfigValidationFailed, "BlockHaloPlan",
                          "local copy patch references an unknown local block");
            const domain::BlockId source_id =
                domain::BlockId::from_index(infos[patch.source_block].block.block_id());
            const domain::BlockId destination_id =
                domain::BlockId::from_index(infos[patch.destination_block].block.block_id());
            const auto source_it = id_to_local.find(source_id);
            ASSERT_ENSURE(source_it != id_to_local.end() && source_it->second == patch.source_block,
                          ConfigValidationFailed, "BlockHaloPlan",
                          "local copy source block " + std::to_string(source_id.value()) +
                              " is not owned by this rank");
            const auto destination_it = id_to_local.find(destination_id);
            ASSERT_ENSURE(destination_it != id_to_local.end() &&
                              destination_it->second == patch.destination_block,
                          ConfigValidationFailed, "BlockHaloPlan",
                          "local copy destination block " + std::to_string(destination_id.value()) +
                              " is not owned by this rank");
            ASSERT_ENSURE(
                patch.neighbor_block == source_id, ConfigValidationFailed, "BlockHaloPlan",
                "local copy of block " + std::to_string(destination_id.value()) +
                    " names neighbour block " + std::to_string(patch.neighbor_block.value()) +
                    " instead of source block " + std::to_string(source_id.value()));
        }
    }

} // namespace opencal::communication
