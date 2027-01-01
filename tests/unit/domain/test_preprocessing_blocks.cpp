#include <OpenCAL/core/config.hpp>
#include <OpenCAL/decomposition/greedy_balancer.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#undef ASSERT_EQ
#undef ASSERT_NE
#undef ASSERT_LT
#undef ASSERT_LE
#undef ASSERT_GT
#undef ASSERT_GE
#undef ASSERT_NEAR

#include <gtest/gtest.h>

namespace opencal
{
    namespace
    {
        GridSpec make_grid(core::Index nx, core::Index ny, core::Index nz, bool periodic_x = false)
        {
            GridSpec grid;
            grid.Nx = nx;
            grid.Ny = ny;
            grid.Nz = nz;
            grid.domain_min = {0, 0, 0};
            grid.dx = {1, 1, 1};
            grid.per_x = periodic_x;
            return grid;
        }

        std::vector<preprocessing::ZoneDescriptor> make_zones(
            const GridSpec &grid, std::vector<int16_t> &zone_material_ids)
        {
            preprocessing::PreprocessingPipeline pipeline;
            pipeline.set_domain(grid.Nx, grid.Ny, grid.Nz, grid.domain_min, grid.dx);
            pipeline.add_zone(
                "background",
                std::make_shared<preprocessing::BoxIndicator>(
                    core::Vector<core::real_t, 3>{0, 0, 0},
                    core::Vector<core::real_t, 3>{static_cast<core::real_t>(grid.Nx),
                                                  static_cast<core::real_t>(grid.Ny),
                                                  static_cast<core::real_t>(grid.Nz)}),
                NodeFlag::FLUID, "", {0, 0, 0}, 1.0, 1, 0, 0.0, "fluid");
            pipeline.add_zone(
                "obstacle",
                std::make_shared<preprocessing::BoxIndicator>(
                    core::Vector<core::real_t, 3>{2, 2, 1}, core::Vector<core::real_t, 3>{5, 4, 3}),
                NodeFlag::SOLID_BOUNCE_BACK, "BounceBack", {0, 0, 0}, 1.0, 1, 0, 0.0, "wall");
            pipeline.add_zone(
                "inlet",
                std::make_shared<preprocessing::BoxIndicator>(
                    core::Vector<core::real_t, 3>{1, 1, 1}, core::Vector<core::real_t, 3>{2, 3, 2}),
                NodeFlag::INLET_VELOCITY, "VelocityInlet", {0.1, 0, 0}, 1.0, 1, 0, 0.0, "inlet");
            zone_material_ids = {0, 1, 2};
            return pipeline.describe_zones();
        }

        TEST(PreprocessingBlocks, SingleBlockAppliesZonesInOrder)
        {
            const GridSpec grid = make_grid(6, 5, 4);
            std::vector<int16_t> zone_material_ids;
            const auto zones = make_zones(grid, zone_material_ids);
            const domain::BlockDomain block(0, grid.Nx, grid.Ny, grid.Nz, 0, 0, 0, 0, 0, 0, 0,
                                            false, false, false);
            const auto result =
                preprocessing::preprocess_block(zones, zone_material_ids, block, grid);

            const domain::GridGeometry global(grid);
            const auto flat = [&](int x, int y, int z)
            { return global.flat_index(core::LatticeIndex{x, y, z}); };

            ASSERT_EQ(result.flag_field.num_nodes(), grid.num_nodes());
            ASSERT_EQ(result.material_ids.size(), static_cast<std::size_t>(grid.num_nodes()));
            ASSERT_EQ(result.solid.size(), static_cast<std::size_t>(grid.num_nodes()));

            EXPECT_EQ(result.flag_field.get_flag(flat(0, 0, 0)), NodeFlag::FLUID);
            EXPECT_EQ(result.material_ids[static_cast<std::size_t>(flat(0, 0, 0))], 0);
            EXPECT_EQ(result.solid[static_cast<std::size_t>(flat(0, 0, 0))], 0);

            EXPECT_EQ(result.flag_field.get_flag(flat(3, 3, 2)), NodeFlag::SOLID_BOUNCE_BACK);
            EXPECT_EQ(result.material_ids[static_cast<std::size_t>(flat(3, 3, 2))], 1);
            EXPECT_EQ(result.solid[static_cast<std::size_t>(flat(3, 3, 2))], 1);

            // 后注册的入口覆盖障碍区重叠的格点。
            EXPECT_EQ(result.flag_field.get_flag(flat(1, 1, 1)), NodeFlag::INLET_VELOCITY);
            EXPECT_EQ(result.material_ids[static_cast<std::size_t>(flat(1, 1, 1))], 2);
            EXPECT_EQ(result.solid[static_cast<std::size_t>(flat(1, 1, 1))], 0);
        }

        TEST(PreprocessingBlocks, LocalBlocksMatchGlobalScan)
        {
            const GridSpec grid = make_grid(8, 6, 4);
            std::vector<int16_t> zone_material_ids;
            const auto zones = make_zones(grid, zone_material_ids);
            const domain::GridGeometry global(grid);

            const domain::BlockDomain global_block(0, grid.Nx, grid.Ny, grid.Nz, 0, 0, 0, 0, 0, 0,
                                                   0, false, false, false);
            const auto expected =
                preprocessing::preprocess_block(zones, zone_material_ids, global_block, grid);

            constexpr core::Index kInnerX = 4;
            constexpr core::Index kInnerY = 3;
            for (int row = 0; row < 2; ++row)
            {
                for (int col = 0; col < 2; ++col)
                {
                    const core::Index block_id = static_cast<core::Index>(row * 2 + col);
                    const domain::BlockDomain block(block_id, kInnerX + 2, kInnerY + 2, grid.Nz, 1,
                                                    1, 0, static_cast<core::Index>(col) * kInnerX,
                                                    static_cast<core::Index>(row) * kInnerY, 0, 0,
                                                    false, false, false);
                    const auto local =
                        preprocessing::preprocess_block(zones, zone_material_ids, block, grid);
                    const domain::BlockGeometry geometry(block, global);

                    geometry.for_each_memory_cell(
                        [&](const core::LatticeIndex &, const core::LatticeIndex &global_cell,
                            core::Index local_index)
                        {
                            const std::size_t local_slot = static_cast<std::size_t>(local_index);
                            if (!global.box().contains(global_cell))
                            {
                                EXPECT_EQ(local.flag_field.get_flag(local_index),
                                          NodeFlag::SOLID_BOUNCE_BACK);
                                EXPECT_EQ(local.material_ids[local_slot], 0);
                                EXPECT_EQ(local.solid[local_slot], 1);
                                return;
                            }
                            const std::size_t global_slot =
                                static_cast<std::size_t>(global.flat_index(global_cell));
                            EXPECT_EQ(local.flag_field.get_flag(local_index),
                                      expected.flag_field.get_flag(
                                          static_cast<core::Index>(global_slot)));
                            EXPECT_EQ(local.material_ids[local_slot],
                                      expected.material_ids[global_slot]);
                            EXPECT_EQ(local.solid[local_slot], expected.solid[global_slot]);
                        });
                }
            }
        }

        TEST(PreprocessingBlocks, PeriodicHaloMatchesWrappedGlobalCell)
        {
            const GridSpec grid = make_grid(8, 4, 1, /*periodic_x=*/true);
            std::vector<int16_t> zone_material_ids;
            const auto zones = make_zones(grid, zone_material_ids);
            const domain::GridGeometry global(grid);

            const domain::BlockDomain global_block(0, grid.Nx, grid.Ny, grid.Nz, 0, 0, 0, 0, 0, 0,
                                                   0, true, false, false);
            const auto expected =
                preprocessing::preprocess_block(zones, zone_material_ids, global_block, grid);

            const domain::BlockDomain block(1, 6, 4, 1, 1, 0, 0, 4, 0, 0, 0, true, false, false);
            const auto local =
                preprocessing::preprocess_block(zones, zone_material_ids, block, grid);
            const domain::BlockGeometry geometry(block, global);

            geometry.for_each_memory_cell(
                [&](const core::LatticeIndex &, const core::LatticeIndex &global_cell,
                    core::Index local_index)
                {
                    const std::size_t local_slot = static_cast<std::size_t>(local_index);
                    const std::size_t global_slot =
                        static_cast<std::size_t>(global.flat_index(global_cell));
                    EXPECT_EQ(local.flag_field.get_flag(local_index),
                              expected.flag_field.get_flag(static_cast<core::Index>(global_slot)));
                    EXPECT_EQ(local.material_ids[local_slot], expected.material_ids[global_slot]);
                    EXPECT_EQ(local.solid[local_slot], expected.solid[global_slot]);
                });
        }

        // 圆柱绕流类几何：块权重取稀疏采样的流体占比后，4 个 rank 分到的流体节点数
        // 应基本均衡；同一组块用均匀权重时，全固体/少流体的块会挤在个别 rank 上。
        TEST(PreprocessingBlocks, WeightedEstimateBalancesFluidNodesAcrossRanks)
        {
            const GridSpec grid = make_grid(64, 32, 1);
            const domain::GridGeometry global(grid);

            preprocessing::PreprocessingPipeline pipeline;
            pipeline.set_domain(grid.Nx, grid.Ny, grid.Nz, grid.domain_min, grid.dx);
            pipeline.add_zone("obstacle",
                              std::make_shared<preprocessing::CylinderIndicator>(
                                  core::Vector<core::real_t, 3>{32.0F, 16.0F, 0.0F}, 9.0F,
                                  /*axis=*/2,
                                  /*height=*/0.0F),
                              NodeFlag::SOLID_BOUNCE_BACK, "BounceBack");
            const std::vector<int16_t> zone_material_ids = {0};
            const auto zones = pipeline.describe_zones();

            domain::BlockDecompositionSpec spec;
            spec.blocks = {8, 2, 1};
            spec.halo_radius = 1;
            auto forest =
                domain::DomainDecomposer::generate_uniform(grid.Nx, grid.Ny, grid.Nz, spec);
            forest.set_global_grid(grid);

            decomposition::BlockWeights weights;
            weights.reserve(forest.blocks().size());
            for (const auto &block : forest.blocks())
            {
                const double fraction = preprocessing::estimate_fluid_fraction(zones, *block, grid);
                const auto inner = static_cast<core::Index>(block->num_inner_nodes());
                const auto weighted =
                    static_cast<core::Index>(static_cast<double>(inner) * fraction + 0.5);
                weights.push_back(weighted > 0 ? weighted : core::Index(1));
            }
            ASSERT_EQ(weights.size(), forest.blocks().size());
            EXPECT_LT(*std::min_element(weights.begin(), weights.end()),
                      *std::max_element(weights.begin(), weights.end()));

            decomposition::GreedyBalancer balancer;
            const auto weighted_assignment = balancer.assign(forest, 4, weights);
            const auto uniform_assignment = balancer.assign(forest, 4, {});

            auto fluid_per_rank = [&](const std::vector<std::vector<core::Index>> &assignment)
            {
                std::vector<core::Index> counts(assignment.size(), 0);
                for (std::size_t rank = 0; rank < assignment.size(); ++rank)
                {
                    for (core::Index block_id : assignment[rank])
                    {
                        const domain::BlockDomain *block = forest.get_block(block_id);
                        if (block == nullptr)
                        {
                            ADD_FAILURE() << "assignment names unknown block " << block_id;
                            continue;
                        }
                        const auto result = preprocessing::preprocess_block(
                            zones, zone_material_ids, *block, grid, /*build_material_ids=*/false);
                        const domain::BlockGeometry geometry(*block, global);
                        geometry.for_each_memory_cell(
                            [&](const core::LatticeIndex &memory_cell, const core::LatticeIndex &,
                                core::Index local_index)
                            {
                                const bool inner =
                                    memory_cell.x >= static_cast<int>(block->inner_x_begin()) &&
                                    memory_cell.x < static_cast<int>(block->inner_x_end()) &&
                                    memory_cell.y >= static_cast<int>(block->inner_y_begin()) &&
                                    memory_cell.y < static_cast<int>(block->inner_y_end()) &&
                                    memory_cell.z >= static_cast<int>(block->inner_z_begin()) &&
                                    memory_cell.z < static_cast<int>(block->inner_z_end());
                                if (inner &&
                                    result.solid[static_cast<std::size_t>(local_index)] == 0)
                                    ++counts[rank];
                            });
                    }
                }
                return counts;
            };

            auto spread = [](const std::vector<core::Index> &counts)
            {
                const double total = static_cast<double>(
                    std::accumulate(counts.begin(), counts.end(), core::Index(0)));
                const auto range = std::minmax_element(counts.begin(), counts.end());
                const double mean = total / static_cast<double>(counts.size());
                return mean > 0.0 ? static_cast<double>(*range.second - *range.first) / mean : 0.0;
            };

            const auto weighted_counts = fluid_per_rank(weighted_assignment);
            const auto uniform_counts = fluid_per_rank(uniform_assignment);
            EXPECT_LE(spread(weighted_counts), 0.10)
                << "weighted assignment fluid counts per rank are not balanced";
            EXPECT_GT(spread(uniform_counts), spread(weighted_counts));
        }
    } // namespace
} // namespace opencal
