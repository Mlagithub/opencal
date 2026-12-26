#include <OpenCAL/pipeline/moment/moment_block_projector.hpp>

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/block_id.hpp>

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <utility>

namespace opencal::pipeline::moment
{
    namespace
    {
        std::string format_coords(const core::LatticeIndex &cell)
        {
            return " at global coordinate (" + std::to_string(cell.x) + ", " +
                   std::to_string(cell.y) + ", " + std::to_string(cell.z) + ")";
        }
    } // namespace

    MomentBlockProjector::MomentBlockProjector(
        const domain::DecompositionTopology &topology,
        std::vector<const std::vector<std::uint8_t> *> solids,
        const boundaries::moment::BoundaryKindTraitsTable &traits, BackendKind backend)
        : topology_(&topology), solids_(std::move(solids)), traits_(traits)
    {
        if (!solids_.empty())
        {
            ASSERT_ENSURE(solids_.size() == topology_->local_block_count(), ConfigValidationFailed,
                          "MomentBlockProjector",
                          "solid view count " + std::to_string(solids_.size()) +
                              " does not match the local block count " +
                              std::to_string(topology_->local_block_count()));
            for (std::size_t local_block_index = 0; local_block_index < solids_.size();
                 ++local_block_index)
            {
                const auto &block = topology_->local_block(local_block_index).block();
                ASSERT_ENSURE(solids_[local_block_index] != nullptr, ConfigValidationFailed,
                              "MomentBlockProjector",
                              "solid view for block " + std::to_string(block.block_id()) +
                                  " is missing");
                ASSERT_ENSURE(solids_[local_block_index]->size() ==
                                  static_cast<std::size_t>(block.total_nodes()),
                              ConfigValidationFailed, "MomentBlockProjector",
                              "solid view for block " + std::to_string(block.block_id()) + " has " +
                                  std::to_string(solids_[local_block_index]->size()) +
                                  " nodes, expected " + std::to_string(block.total_nodes()));
            }
        }

        if (backend == BackendKind::Cuda && topology_->global_block_count() > 1)
        {
            std::unordered_map<int, std::size_t> first_by_rank;
            for (std::size_t index = 0; index < topology_->global_block_count(); ++index)
            {
                const int rank = topology_->global_owner_rank(index);
                const auto inserted = first_by_rank.emplace(rank, index);
                if (inserted.second)
                    continue;
                const domain::BlockDomain &first = topology_->global_block(inserted.first->second);
                const domain::BlockDomain &current = topology_->global_block(index);
                if (first.nx() == current.nx() && first.ny() == current.ny() &&
                    first.nz() == current.nz())
                    continue;
                ASSERT_ENSURE(
                    false, ConfigValidationFailed, "Execution.Blocks",
                    "the Cuda moment backend requires every block on a rank to have identical "
                    "local dimensions; block " +
                        std::to_string(first.block_id()) + " (" + std::to_string(first.nx()) + "x" +
                        std::to_string(first.ny()) + "x" + std::to_string(first.nz()) +
                        ") and block " + std::to_string(current.block_id()) + " (" +
                        std::to_string(current.nx()) + "x" + std::to_string(current.ny()) + "x" +
                        std::to_string(current.nz()) + ") share rank " + std::to_string(rank));
            }
        }
    }

    LinkPartition MomentBlockProjector::partition_cut_links(
        const std::vector<core::SurfaceData> &global_links) const
    {
        const domain::DecompositionTopology &topology = *topology_;
        const domain::GridGeometry &grid = topology.grid();
        LinkPartition result;
        result.links.resize(topology.local_block_count());

        for (const core::SurfaceData &link : global_links)
        {
            const core::LatticeIndex fluid_cell = grid.coords(link.fluid_idx);
            const std::optional<domain::BlockId> owner_id = topology.owner_of(fluid_cell);
            if (!owner_id)
            {
                result.error = "cut link fluid node " + std::to_string(link.fluid_idx) +
                               format_coords(fluid_cell) + " lies outside every block interior";
                return result;
            }
            const std::optional<std::size_t> local_owner = topology.local_index_of(*owner_id);
            if (!local_owner)
                continue;

            const domain::BlockGeometry &geometry = topology.local_block(*local_owner);
            const domain::BlockDomain &block = geometry.block();
            const domain::MemoryLookup local_fluid = geometry.to_memory_unwrapped(fluid_cell);
            if (!local_fluid.ok())
            {
                result.error = "cut link fluid node " + std::to_string(link.fluid_idx) +
                               " cannot be addressed in block " + std::to_string(block.block_id());
                return result;
            }

            const core::LatticeIndex wall_cell = grid.coords(link.wall_idx);
            const domain::MemoryLookup local_wall = geometry.to_memory(wall_cell);
            if (!local_wall.ok())
            {
                std::string message = "cut link wall node " + std::to_string(link.wall_idx) +
                                      format_coords(wall_cell) + " ";
                if (local_wall.status == domain::MemoryLookupStatus::Ambiguous)
                    message += "has more than one periodic image in the memory of "
                               "block " +
                               std::to_string(block.block_id()) +
                               "; the block spans more than one period";
                else
                    message += "lies outside the memory of block " +
                               std::to_string(block.block_id()) + " (its halo is too thin)";
                result.error = std::move(message);
                return result;
            }

            core::SurfaceData local = link;
            local.fluid_idx = local_fluid.index;
            local.wall_idx = local_wall.index;
            result.links[*local_owner].push_back(local);
        }
        return result;
    }

    BoundaryProjection MomentBlockProjector::project_boundary_spec(
        const BoundaryProjectionRequest &request) const
    {
        const domain::DecompositionTopology &topology = *topology_;
        const domain::GridGeometry &grid = topology.grid();
        const std::string &zone_name = request.zone_name;
        const std::string &boundary_name = request.boundary_name;
        const BoundaryKind kind = request.kind;
        BoundaryProjection result;
        if (request.global_spec == nullptr)
        {
            result.error =
                "zone '" + zone_name + "' (" + boundary_name + "): missing global boundary spec";
            return result;
        }
        const boundaries::moment::BoundarySpec &global_spec = *request.global_spec;
        const std::size_t local_count = topology.local_block_count();
        result.specs.resize(local_count);
        const bool has_node_velocity = !global_spec.node_velocity.empty();
        const bool check_donor = traits_.reads_donor(kind);

        struct LocalPatchEntry
        {
            std::size_t patch_index;
            core::LatticeIndex cell;
        };

        // 单遍分桶：每个全局 patch 节点只做一次坐标解码和一次 owner 查询，
        // 再按本地块分组，避免“本地块数 × 全局 patch 数”的嵌套扫描。
        std::vector<std::vector<LocalPatchEntry>> buckets(local_count);
        std::size_t uncovered = 0;
        for (std::size_t pi = 0; pi < global_spec.patch.size(); ++pi)
        {
            const core::LatticeIndex cell = grid.coords(global_spec.patch[pi].node);
            const std::optional<domain::BlockId> owner = topology.owner_of(cell);
            if (!owner)
            {
                ++uncovered;
                continue;
            }
            const std::optional<std::size_t> local = topology.local_index_of(*owner);
            if (!local)
                continue;
            buckets[*local].push_back({pi, cell});
        }
        if (uncovered != 0)
        {
            result.error = "zone '" + zone_name + "' (" + boundary_name +
                           "): " + std::to_string(uncovered) +
                           " patch node(s) lie outside every block interior";
            return result;
        }

        for (std::size_t local_block_index = 0; local_block_index < local_count;
             ++local_block_index)
        {
            const domain::BlockGeometry &geometry = topology.local_block(local_block_index);
            const domain::BlockDomain &block = geometry.block();
            auto &out = result.specs[local_block_index];
            // 只复制标量元数据，逐节点内容由分桶后按需追加，避免按块数重复
            // 复制整份全局 patch 与 node_velocity。
            out.name = global_spec.name;
            out.role = global_spec.role;
            out.velocity = global_spec.velocity;
            out.ramp_steps = global_spec.ramp_steps;
            out.rho = global_spec.rho;
            out.coefficient = global_spec.coefficient;
            out.axis = global_spec.axis;
            out.wall_dir = global_spec.wall_dir;
            out.zone_id = global_spec.zone_id;
            out.kind = global_spec.kind;
            out.patch.clear();
            out.node_velocity.clear();
            const auto &entries = buckets[local_block_index];
            out.patch.reserve(entries.size());
            if (has_node_velocity)
                out.node_velocity.reserve(entries.size());

            for (const LocalPatchEntry &entry : entries)
            {
                const std::size_t pi = entry.patch_index;
                const boundaries::PatchNode &p = global_spec.patch[pi];
                const core::LatticeIndex cell = entry.cell;
                if (!geometry.owns_inner(cell))
                    continue;

                const domain::MemoryLookup local_node = geometry.to_memory(cell);
                if (!local_node.ok())
                {
                    result.error = "zone '" + zone_name + "' (" + boundary_name + ") block " +
                                   std::to_string(block.block_id()) + ": patch node " +
                                   std::to_string(p.node) + " cannot be addressed in block memory" +
                                   (local_node.status == domain::MemoryLookupStatus::Ambiguous
                                        ? " (more than one periodic image fits)"
                                        : "");
                    return result;
                }

                boundaries::PatchNode local;
                local.node = local_node.index;
                if (p.has_donor && check_donor)
                {
                    const core::LatticeIndex donor_cell = grid.coords(p.donor);
                    if (!geometry.owns_inner(donor_cell))
                    {
                        result.error = "zone '" + zone_name + "' (" + boundary_name + ") block " +
                                       std::to_string(block.block_id()) + ": donor " +
                                       std::to_string(p.donor) + " of patch node " +
                                       std::to_string(p.node) +
                                       " lies outside the block interior; the donor must "
                                       "be an inner cell of the same block";
                        return result;
                    }
                    const domain::MemoryLookup local_donor = geometry.to_memory(donor_cell);
                    if (!local_donor.ok())
                    {
                        result.error = "zone '" + zone_name + "' (" + boundary_name + ") block " +
                                       std::to_string(block.block_id()) + ": donor " +
                                       std::to_string(p.donor) +
                                       " cannot be addressed in block memory" +
                                       (local_donor.status == domain::MemoryLookupStatus::Ambiguous
                                            ? " (more than one periodic image fits)"
                                            : "");
                        return result;
                    }
                    if (solids_.empty())
                    {
                        result.error = "zone '" + zone_name + "' (" + boundary_name + ") block " +
                                       std::to_string(block.block_id()) +
                                       ": solid mask is unavailable for donor validation";
                        return result;
                    }
                    const std::vector<std::uint8_t> &solid = *solids_[local_block_index];
                    if (local_donor.index >= solid.size())
                    {
                        result.error = "zone '" + zone_name + "' (" + boundary_name + ") block " +
                                       std::to_string(block.block_id()) + ": donor " +
                                       std::to_string(p.donor) + " exceeds the block solid mask";
                        return result;
                    }
                    if (solid[local_donor.index] != 0)
                    {
                        result.error = "zone '" + zone_name + "' (" + boundary_name + ") block " +
                                       std::to_string(block.block_id()) + ": donor " +
                                       std::to_string(p.donor) + " is a solid node";
                        return result;
                    }
                    local.donor = local_donor.index;
                    local.has_donor = true;
                }
                else
                {
                    local.donor = 0;
                    local.has_donor = false;
                }

                out.patch.push_back(local);
                if (has_node_velocity)
                    out.node_velocity.push_back(global_spec.node_velocity[pi]);
            }
        }
        return result;
    }

    std::string MomentBlockProjector::validation_error(
        const BoundaryValidationRequest &request) const
    {
        if (request.local_block_index >= topology_->local_block_count())
            return "zone '" + request.zone_name + "' (" + request.boundary_name +
                   ") cannot be validated for an unknown block";
        const boundaries::moment::BoundaryKindTraits traits = traits_.traits(request.kind);
        if (traits.validate == nullptr)
            return {};
        if (request.spec == nullptr)
            return "zone '" + request.zone_name + "' (" + request.boundary_name +
                   ") has no boundary spec to validate";
        if (solids_.empty())
            return "zone '" + request.zone_name + "' (" + request.boundary_name + ") block " +
                   std::to_string(
                       topology_->local_block(request.local_block_index).block().block_id()) +
                   ": solid mask is unavailable for boundary validation";
        const std::vector<std::uint8_t> *solid = solids_[request.local_block_index];

        boundaries::moment::BoundaryValidationContext context;
        context.geometry = &topology_->local_block(request.local_block_index);
        context.solid = solid;
        context.flags = request.flags;
        context.spec = request.spec;
        context.zone_name = &request.zone_name;
        context.boundary_name = &request.boundary_name;
        return traits.validate(context);
    }
} // namespace opencal::pipeline::moment
