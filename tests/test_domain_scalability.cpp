#include <OpenCAL/boundaries/moment/boundary_kind_traits.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/decomposition_topology.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <OpenCAL/pipeline/moment/moment_block_projector.hpp>

#undef ASSERT_EQ
#undef ASSERT_NE
#undef ASSERT_LT
#undef ASSERT_LE
#undef ASSERT_GT
#undef ASSERT_GE
#undef ASSERT_NEAR

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace core = opencal::core;
namespace domain = opencal::domain;
namespace boundaries = opencal::boundaries::moment;
namespace moment_proj = opencal::pipeline::moment;
using core::Index;
using core::LatticeIndex;

namespace
{
    domain::BlockDomain make_block(Index id, Index nx, Index ny, Index nz, int hx, int hy, int hz,
                                   Index ox, Index oy, Index oz)
    {
        return domain::BlockDomain(id, nx, ny, nz, hx, hy, hz, ox, oy, oz, 0, false, false, false);
    }

    boundaries::BoundaryKindTraitsTable make_traits()
    {
        return boundaries::make_builtin_moment_boundary_traits();
    }

    std::string custom_patch_validator(const boundaries::BoundaryValidationContext &context)
    {
        if (context.zone_name == nullptr || *context.zone_name != "custom")
            return "custom policy received the wrong zone";
        if (context.spec == nullptr || context.spec->patch.empty())
            return "custom policy received an empty patch";
        if (context.geometry == nullptr || context.solid == nullptr)
            return "custom policy received no block context";
        return context.spec->patch[0].node == 1 ? "custom policy rejected the patch" : "";
    }

    // 棋盘式分解：每块内区 2x2，含一圈 halo，便于构造上千块的合成拓扑。
    struct SyntheticGrid
    {
        Index nx;
        Index ny;
        Index nz;
        std::vector<domain::BlockDomain> blocks;
    };

    SyntheticGrid make_block_grid(Index block_cols, Index block_rows)
    {
        SyntheticGrid grid;
        grid.nx = block_cols * 2;
        grid.ny = block_rows * 2;
        grid.nz = 1;
        grid.blocks.reserve(static_cast<std::size_t>(block_cols * block_rows));
        for (Index row = 0; row < block_rows; ++row)
        {
            for (Index col = 0; col < block_cols; ++col)
            {
                const Index id = row * block_cols + col;
                grid.blocks.push_back(make_block(id, 4, 4, 1, 1, 1, 0, col * 2, row * 2, 0));
            }
        }
        return grid;
    }

    void expect_owner(const domain::DecompositionTopology &topology, Index block_cols, Index nx,
                      Index ny)
    {
        for (Index y = 0; y < ny; ++y)
        {
            for (Index x = 0; x < nx; ++x)
            {
                const std::optional<domain::BlockId> owner =
                    topology.owner_of(LatticeIndex{static_cast<int>(x), static_cast<int>(y), 0});
                ASSERT_TRUE(owner.has_value());
                const Index expected = (y / 2) * block_cols + (x / 2);
                EXPECT_EQ(owner->value(), expected);
            }
        }
        EXPECT_FALSE(topology.owner_of(LatticeIndex{-1, 0, 0}).has_value());
        EXPECT_FALSE(topology.owner_of(LatticeIndex{static_cast<int>(nx), 0, 0}).has_value());
    }

    TEST(BlockGeometry, BatchTraversalMatchesPerCellMapping)
    {
        const domain::BlockDomain block = make_block(3, 5, 3, 2, 1, 1, 0, 1, 1, 0);
        const domain::GridGeometry grid(8, 6, 4, true, false, true);
        const domain::BlockGeometry geometry(block, grid);

        std::vector<Index> batch_order;
        geometry.for_each_memory_cell(
            [&](const LatticeIndex &memory, const LatticeIndex &global, Index memory_index)
            {
                EXPECT_EQ(memory_index, geometry.to_memory_index(memory));
                EXPECT_EQ(global, geometry.to_global(memory));
                batch_order.push_back(memory_index);
            });
        ASSERT_EQ(batch_order.size(), static_cast<std::size_t>(block.total_nodes()));
        for (std::size_t i = 0; i < batch_order.size(); ++i)
            EXPECT_EQ(batch_order[i], static_cast<Index>(i));

        std::vector<Index> inner_batch;
        geometry.for_each_inner_cell(
            [&](const LatticeIndex &memory, const LatticeIndex &global, Index memory_index)
            {
                EXPECT_TRUE(geometry.contains_inner_memory(memory));
                EXPECT_EQ(memory_index, geometry.to_memory_index(memory));
                EXPECT_EQ(global, geometry.to_global(memory));
                inner_batch.push_back(memory_index);
            });
        std::vector<Index> inner_manual;
        for (int z = block.inner_z_begin(); z < static_cast<int>(block.inner_z_end()); ++z)
            for (int y = block.inner_y_begin(); y < static_cast<int>(block.inner_y_end()); ++y)
                for (int x = block.inner_x_begin(); x < static_cast<int>(block.inner_x_end()); ++x)
                    inner_manual.push_back(geometry.to_memory_index(LatticeIndex{x, y, z}));
        EXPECT_EQ(inner_batch, inner_manual);
    }

    TEST(DecompositionTopology, LargeBlockGridOwnerLookupMatchesFormula)
    {
        constexpr Index kBlocksX = 32;
        constexpr Index kBlocksY = 32;
        SyntheticGrid synthetic = make_block_grid(kBlocksX, kBlocksY);
        const domain::GridGeometry grid(synthetic.nx, synthetic.ny, synthetic.nz);
        std::vector<int> owners(synthetic.blocks.size());
        for (std::size_t i = 0; i < owners.size(); ++i)
            owners[i] = static_cast<int>(i % 4);
        const domain::DecompositionTopology topology =
            domain::DecompositionTopology::build(synthetic.blocks, synthetic.blocks, owners, grid);
        EXPECT_EQ(topology.global_block_count(), synthetic.blocks.size());
        expect_owner(topology, kBlocksX, synthetic.nx, synthetic.ny);
    }

    TEST(MomentBlockProjector, MultiRankBucketingKeepsLocalOrder)
    {
        constexpr Index kBlocksX = 4;
        constexpr Index kBlocksY = 4;
        SyntheticGrid synthetic = make_block_grid(kBlocksX, kBlocksY);
        // 四个象限归属四个 rank；rank 1 负责右上象限的两列四块。
        std::vector<int> owners(synthetic.blocks.size());
        std::vector<domain::BlockDomain> local_blocks;
        for (Index row = 0; row < kBlocksY; ++row)
        {
            for (Index col = 0; col < kBlocksX; ++col)
            {
                const Index id = row * kBlocksX + col;
                owners[id] = static_cast<int>((row / 2) * 2 + (col / 2));
                if (col >= 2 && col < 4 && row < 2)
                    local_blocks.push_back(synthetic.blocks[id]);
            }
        }
        const domain::GridGeometry grid(synthetic.nx, synthetic.ny, synthetic.nz);
        const domain::DecompositionTopology topology =
            domain::DecompositionTopology::build(synthetic.blocks, local_blocks, owners, grid);
        EXPECT_EQ(topology.local_block_count(), 4);

        const auto traits = make_traits();
        std::vector<std::vector<std::uint8_t>> solid_store;
        solid_store.reserve(topology.local_block_count());
        std::vector<const std::vector<std::uint8_t> *> solids;
        solids.reserve(topology.local_block_count());
        for (std::size_t local_block_index = 0; local_block_index < topology.local_block_count();
             ++local_block_index)
        {
            const auto total = static_cast<std::size_t>(
                topology.local_block(local_block_index).block().total_nodes());
            solid_store.emplace_back(total, std::uint8_t(0));
            solids.push_back(&solid_store.back());
        }
        const moment_proj::MomentBlockProjector projector(topology, solids, traits);

        std::vector<core::SurfaceData> links;
        const Index link_total = synthetic.nx * synthetic.ny;
        links.reserve(static_cast<std::size_t>(link_total));
        for (Index y = 0; y < synthetic.ny; ++y)
        {
            for (Index x = 0; x < synthetic.nx; ++x)
            {
                core::SurfaceData link;
                link.fluid_idx = y * synthetic.nx + x;
                link.wall_idx = y * synthetic.nx + (x + 1 < synthetic.nx ? x + 1 : x);
                link.zone_id = static_cast<int>(x);
                links.push_back(link);
            }
        }
        const auto partition = projector.partition_cut_links(links);
        ASSERT_TRUE(partition.ok()) << partition.error;
        ASSERT_EQ(partition.links.size(), std::size_t(4));

        std::size_t total_local = 0;
        for (std::size_t local_block_index = 0; local_block_index < partition.links.size();
             ++local_block_index)
        {
            const Index block_id = topology.local_block(local_block_index).block().block_id();
            const Index col = block_id % kBlocksX;
            const Index row = block_id / kBlocksX;
            const Index expected_count = 2 * 2;
            EXPECT_EQ(partition.links[local_block_index].size(), expected_count);
            total_local += partition.links[local_block_index].size();
            // 每块的 link 必须来自该块内区，且保持全局输入顺序。
            const domain::BlockGeometry &geometry = topology.local_block(local_block_index);
            for (const core::SurfaceData &link : partition.links[local_block_index])
            {
                const Index flat = link.fluid_idx;
                const LatticeIndex memory = geometry.from_memory_index(flat);
                const LatticeIndex global = geometry.to_global(memory);
                EXPECT_TRUE(geometry.owns_inner(global));
                EXPECT_GE(global.x, static_cast<int>(col * 2));
                EXPECT_LT(global.x, static_cast<int>(col * 2 + 2));
                EXPECT_GE(global.y, static_cast<int>(row * 2));
                EXPECT_LT(global.y, static_cast<int>(row * 2 + 2));
            }
        }
        EXPECT_EQ(total_local, std::size_t(4 * 2 * 2));

        boundaries::BoundarySpec spec;
        spec.name = "top";
        for (Index x = 0; x < synthetic.nx; ++x)
        {
            spec.patch.push_back(
                {static_cast<Index>(x), static_cast<Index>(synthetic.nx + x), true});
            spec.node_velocity.push_back({static_cast<core::real_t>(x), 0, 0});
        }
        const auto projection = projector.project_boundary_spec(
            {"top", "Symmetry", opencal::BoundaryKind::Symmetry, &spec});
        ASSERT_TRUE(projection.ok()) << projection.error;
        ASSERT_EQ(projection.specs.size(), local_blocks.size());
        std::size_t projected_nodes = 0;
        for (std::size_t local_block_index = 0; local_block_index < local_blocks.size();
             ++local_block_index)
        {
            const Index block_id = topology.local_block(local_block_index).block().block_id();
            const Index col = block_id % kBlocksX;
            if (block_id / kBlocksX != 0)
            {
                EXPECT_TRUE(projection.specs[local_block_index].patch.empty());
                continue;
            }
            // 右上象限 row=0 的 col=2/3 两块各拿到 2 个节点。
            EXPECT_EQ(projection.specs[local_block_index].patch.size(), std::size_t(2));
            projected_nodes += projection.specs[local_block_index].patch.size();
            for (std::size_t k = 0; k < projection.specs[local_block_index].patch.size(); ++k)
            {
                const Index global_x = col * 2 + static_cast<Index>(k);
                EXPECT_EQ(projection.specs[local_block_index].node_velocity[k][0],
                          static_cast<core::real_t>(global_x));
            }
        }
        EXPECT_EQ(projected_nodes, std::size_t(4));
    }

    TEST(MomentBlockProjector, SinglePassProjectionMatchesPatchOrder)
    {
        constexpr Index kBlocksX = 8;
        constexpr Index kBlocksY = 8;
        SyntheticGrid synthetic = make_block_grid(kBlocksX, kBlocksY);
        const domain::GridGeometry grid(synthetic.nx, synthetic.ny, synthetic.nz);
        const domain::DecompositionTopology topology =
            domain::DecompositionTopology::build(synthetic.blocks, synthetic.blocks, {}, grid);
        const auto traits = make_traits();
        const moment_proj::MomentBlockProjector projector(topology, {}, traits);

        boundaries::BoundarySpec spec;
        spec.name = "all";
        for (Index y = 0; y < synthetic.ny; ++y)
        {
            for (Index x = 0; x < synthetic.nx; ++x)
            {
                const Index flat = y * synthetic.nx + x;
                spec.patch.push_back({flat, flat, true});
            }
        }
        spec.node_velocity.resize(spec.patch.size());
        for (std::size_t i = 0; i < spec.node_velocity.size(); ++i)
            spec.node_velocity[i] = {static_cast<core::real_t>(i), 0, 0};
        // VelocityInlet 不读取 donor，但仍需覆盖全部 patch 节点的归属。
        const auto projection = projector.project_boundary_spec(
            {"all", "VelocityInlet", opencal::BoundaryKind::VelocityInlet, &spec});
        ASSERT_TRUE(projection.ok()) << projection.error;

        for (std::size_t local_block_index = 0; local_block_index < synthetic.blocks.size();
             ++local_block_index)
        {
            const domain::BlockGeometry &geometry = topology.local_block(local_block_index);
            std::vector<Index> expected_nodes;
            std::vector<std::array<core::real_t, 3>> expected_velocities;
            for (std::size_t pi = 0; pi < spec.patch.size(); ++pi)
            {
                const Index flat = spec.patch[pi].node;
                const LatticeIndex cell = grid.coords(flat);
                if (!geometry.owns_inner(cell))
                    continue;
                const domain::MemoryLookup local = geometry.to_memory(cell);
                ASSERT_TRUE(local.ok());
                expected_nodes.push_back(local.index);
                expected_velocities.push_back(spec.node_velocity[pi]);
            }
            const auto &projected = projection.specs[local_block_index];
            EXPECT_EQ(projected.patch.size(), expected_nodes.size());
            for (std::size_t k = 0; k < expected_nodes.size(); ++k)
            {
                EXPECT_EQ(projected.patch[k].node, expected_nodes[k]);
                EXPECT_FALSE(projected.patch[k].has_donor);
                EXPECT_EQ(projected.node_velocity[k], expected_velocities[k]);
            }
        }
    }

    TEST(MomentBlockProjector, CustomBoundaryKindRegistersTraitsOnly)
    {
        const std::vector<domain::BlockDomain> blocks{make_block(0, 4, 2, 1, 1, 0, 0, 0, 0, 0),
                                                      make_block(1, 4, 2, 1, 1, 0, 0, 2, 0, 0)};
        const domain::GridGeometry grid(4, 2, 1);
        const domain::DecompositionTopology topology =
            domain::DecompositionTopology::build(blocks, blocks, {}, grid);
        const std::vector<std::vector<std::uint8_t>> solid_store(2,
                                                                 std::vector<std::uint8_t>(8, 0));
        std::vector<const std::vector<std::uint8_t> *> solids{&solid_store[0], &solid_store[1]};
        boundaries::BoundarySpec spec;
        spec.name = "custom";
        // 节点在 block 0 内区，donor 在 block 1 内区：跨块 donor。
        spec.patch.push_back({1, 2, true});

        const opencal::BoundaryKind custom_kind = static_cast<opencal::BoundaryKind>(777);
        const opencal::BoundaryKind validated_kind = static_cast<opencal::BoundaryKind>(778);
        struct TraitsCleanup
        {
            ~TraitsCleanup()
            {
                boundaries::moment_boundary_traits_registry().erase(kind_a);
                boundaries::moment_boundary_traits_registry().erase(kind_b);
            }
            opencal::BoundaryKind kind_a;
            opencal::BoundaryKind kind_b;
        } cleanup{custom_kind, validated_kind};
        EXPECT_THROW(make_traits().reads_donor(custom_kind), opencal::ConfigValidationFailed);
        boundaries::register_moment_boundary_traits(custom_kind, {false, nullptr});
        auto no_donor_traits = make_traits();
        EXPECT_FALSE(no_donor_traits.reads_donor(custom_kind));
        const moment_proj::MomentBlockProjector no_donor_projector(topology, solids,
                                                                   no_donor_traits);
        const auto accepted =
            no_donor_projector.project_boundary_spec({"custom", "Custom", custom_kind, &spec});
        ASSERT_TRUE(accepted.ok()) << accepted.error;
        ASSERT_EQ(accepted.specs[0].patch.size(), std::size_t(1));
        EXPECT_FALSE(accepted.specs[0].patch[0].has_donor);
        const moment_proj::BoundaryValidationRequest no_validator_request{
            0, "custom", "Custom", custom_kind, &spec, nullptr};
        EXPECT_TRUE(no_donor_projector.validation_error(no_validator_request).empty());

        boundaries::register_moment_boundary_traits(custom_kind, {true, nullptr});
        auto donor_traits = make_traits();
        const moment_proj::MomentBlockProjector donor_projector(topology, solids, donor_traits);
        const auto rejected =
            donor_projector.project_boundary_spec({"custom", "Custom", custom_kind, &spec});
        EXPECT_FALSE(rejected.ok());
        EXPECT_NE(rejected.error.find("lies outside the block interior"), std::string::npos);

        boundaries::register_moment_boundary_traits(validated_kind,
                                                    {false, &custom_patch_validator});
        auto validated_traits = make_traits();
        const moment_proj::MomentBlockProjector validated_projector(topology, solids,
                                                                    validated_traits);
        const moment_proj::BoundaryValidationRequest validated_request{
            0, "custom", "Custom", validated_kind, &spec, nullptr};
        EXPECT_EQ(validated_projector.validation_error(validated_request),
                  "custom policy rejected the patch");
        const moment_proj::BoundaryValidationRequest wrong_zone_request{
            0, "other", "Custom", validated_kind, &spec, nullptr};
        EXPECT_EQ(validated_projector.validation_error(wrong_zone_request),
                  "custom policy received the wrong zone");
    }
} // namespace
