#pragma once
// ============================================================================
//  moment_block_projector.hpp — moment block-local geometry projection
// ============================================================================
//
//  Projects global cut-link and boundary descriptions onto the local blocks
//  of a validated DecompositionTopology.  All coordinate conversion goes
//  through GridGeometry and BlockGeometry; boundary-kind behavior comes from
//  BoundaryKindTraitsTable rather than switches in the projector.
//
//  The projector keeps the topology, a value copy of the per-block solid views
//  and the boundary traits so each projection call only carries the
//  request-specific inputs.  Non-empty solid views must match the local block
//  count, be non-null and cover each block's full memory node count; an empty
//  view list is an explicit no-solid mode used only by topology-only queries.

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/boundaries/moment/boundary_kind_traits.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/decomposition_topology.hpp>
#include <OpenCAL/domain/flag_field.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace opencal::pipeline::moment
{
    /// A cut-link plan split into per-local-block lists.
    struct LinkPartition
    {
        std::vector<std::vector<core::SurfaceData>> links;
        std::string error;
        bool ok() const
        {
            return error.empty();
        }
    };

    /// One global boundary spec projected onto the local blocks.
    struct BoundaryProjection
    {
        std::vector<boundaries::moment::BoundarySpec> specs;
        std::string error;
        bool ok() const
        {
            return error.empty();
        }
    };

    /// Request for projecting one global boundary patch onto local blocks.
    struct BoundaryProjectionRequest
    {
        std::string zone_name;
        std::string boundary_name;
        BoundaryKind kind{};
        const boundaries::moment::BoundarySpec *global_spec = nullptr;
    };

    /// Request for validating one block-local boundary patch through traits.
    struct BoundaryValidationRequest
    {
        std::size_t local_block_index = 0;
        std::string zone_name;
        std::string boundary_name;
        BoundaryKind kind{};
        const boundaries::moment::BoundarySpec *spec = nullptr;
        const domain::FlagField *flags = nullptr;
    };

    class MomentBlockProjector
    {
      public:
        MomentBlockProjector(const domain::DecompositionTopology &topology,
                             std::vector<const std::vector<std::uint8_t> *> solids,
                             const boundaries::moment::BoundaryKindTraitsTable &traits,
                             BackendKind backend = BackendKind::CpuSerial);

        const domain::DecompositionTopology &topology() const noexcept
        {
            return *topology_;
        }

        /// Split the global cut-link plan by the block owning each fluid node.
        LinkPartition partition_cut_links(const std::vector<core::SurfaceData> &global_links) const;

        /// Project a global boundary patch onto the local blocks and translate
        /// node/donor indices into local memory indices.
        BoundaryProjection project_boundary_spec(const BoundaryProjectionRequest &request) const;

        /// Run the registered validation strategy for the requested kind and
        /// return its diagnostic, or an empty string when the patch is valid.
        std::string validation_error(const BoundaryValidationRequest &request) const;

      private:
        const domain::DecompositionTopology *topology_;
        std::vector<const std::vector<std::uint8_t> *> solids_;
        boundaries::moment::BoundaryKindTraitsTable traits_;
    };
} // namespace opencal::pipeline::moment
