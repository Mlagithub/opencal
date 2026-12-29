#pragma once
// ============================================================================
//  moment_assembler_state.hpp — per-assembly cold-path state
// ============================================================================
//
//  The state is split from the assembler so the geometry, block, transport,
//  boundary and observer factories can each live in their own implementation
//  unit while sharing the same typed members.

#include <OpenCAL/boundaries/moment/boundary_kind_traits.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/decomposition_topology.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/pipeline/moment/moment_block_projector.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace opencal::pipeline
{
    template <class Lattice, class SgsModel> struct MomentAssemblerState
    {
        using Simulation = scheme::HOMEEngine<Lattice, core::real_t, core::real_t, SgsModel>;
        using Block = typename Simulation::block_t;
        using Scheme = scheme::MomentScheme<Lattice, core::real_t, core::real_t, SgsModel>;

        core::Index nx = 0;
        core::Index ny = 0;
        core::Index nz = 0;
        core::Index nodes = 0;
        std::array<bool, 3> global_periodic{};
        core::real_t omega = 0;
        ModelDefinition definition;
        std::vector<std::vector<core::SurfaceData>> local_links;
        std::size_t local_link_count = 0;
        std::size_t global_link_count = 0;
        std::size_t global_zone_count = 0;
        GridSpec global_grid;
        std::optional<domain::GridGeometry> global_geometry;
        std::size_t n_local_blocks = 0;
        std::vector<domain::BlockDomain> domains;
        std::vector<std::vector<std::uint8_t>> local_solids;
        std::vector<std::vector<std::uint8_t>> owned_masks;
        std::unique_ptr<domain::DecompositionTopology> topology;
        boundaries::moment::BoundaryKindTraitsTable boundary_traits;
        std::vector<const std::vector<std::uint8_t> *> solid_ptrs;
        std::unique_ptr<pipeline::moment::MomentBlockProjector> projector;
        std::vector<std::unique_ptr<Block>> blocks;
        std::unique_ptr<Simulation> engine;
        Simulation *sim = nullptr;
        std::shared_ptr<Scheme> moment_scheme;
        int reconstruction_order = 3;
        bool material_per_node = false;
    };
} // namespace opencal::pipeline
