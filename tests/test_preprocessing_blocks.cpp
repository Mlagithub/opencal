#include <OpenCAL/core/config.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <cstdint>
#include <memory>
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
    } // namespace
} // namespace opencal
