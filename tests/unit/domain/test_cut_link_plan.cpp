#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/preprocessing/cut_link_plan.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>
#include <OpenCAL/preprocessing/link_detector.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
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
        using Lattice = core::lattice::D3Q19;

        GridSpec make_grid(core::Index nx, core::Index ny, core::Index nz, bool periodic_x = false,
                           bool periodic_y = false, bool periodic_z = false)
        {
            GridSpec grid;
            grid.Nx = nx;
            grid.Ny = ny;
            grid.Nz = nz;
            grid.domain_min = {0, 0, 0};
            grid.dx = {1, 1, 1};
            grid.per_x = periodic_x;
            grid.per_y = periodic_y;
            grid.per_z = periodic_z;
            return grid;
        }

        std::vector<preprocessing::ZoneDescriptor> make_sphere_zones(const GridSpec &grid)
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
                NodeFlag::FLUID, "");
            pipeline.add_zone("sphere",
                              std::make_shared<preprocessing::SphereIndicator>(
                                  core::Vector<core::real_t, 3>{5.5, 5.5, 4.0}, 2.6),
                              NodeFlag::SOLID_CURVED, "CurvedWall");
            return pipeline.describe_zones();
        }

        std::vector<preprocessing::ZoneDescriptor> make_step_zones(const GridSpec &grid)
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
                NodeFlag::FLUID, "");
            pipeline.add_zone(
                "step_base",
                std::make_shared<preprocessing::BoxIndicator>(
                    core::Vector<core::real_t, 3>{1, 1, 0},
                    core::Vector<core::real_t, 3>{4, 7, static_cast<core::real_t>(grid.Nz)}),
                NodeFlag::SOLID_BOUNCE_BACK, "BounceBack");
            pipeline.add_zone(
                "step_upper",
                std::make_shared<preprocessing::BoxIndicator>(
                    core::Vector<core::real_t, 3>{4, 1, 0},
                    core::Vector<core::real_t, 3>{7, 4, static_cast<core::real_t>(grid.Nz)}),
                NodeFlag::SOLID_BOUNCE_BACK, "BounceBack");
            return pipeline.describe_zones();
        }

        std::vector<core::SurfaceData> global_plan_oracle(
            const std::vector<preprocessing::ZoneDescriptor> &zones, const domain::FlagField &flags,
            core::span<const std::uint8_t> solid, const GridSpec &grid)
        {
            const std::array<bool, 3> periodic{grid.per_x, grid.per_y, grid.per_z};
            std::vector<core::SurfaceData> links =
                preprocessing::LinkDetector<Lattice>::detect_half_way(solid, grid.Nx, grid.Ny,
                                                                      grid.Nz, periodic);
            const bool has_curved = std::any_of(
                zones.begin(), zones.end(), [](const preprocessing::ZoneDescriptor &zone)
                { return zone.flag_type == NodeFlag::SOLID_CURVED && zone.indicator; });
            if (!has_curved)
                return links;
            links.erase(
                std::remove_if(links.begin(), links.end(), [&](const core::SurfaceData &link)
                               { return flags.get_flag(link.wall_idx) == NodeFlag::SOLID_CURVED; }),
                links.end());
            for (const auto &zone : zones)
            {
                if (zone.flag_type != NodeFlag::SOLID_CURVED || !zone.indicator)
                    continue;
                preprocessing::LinkDetector<Lattice> detector(
                    flags, *zone.indicator, grid.Nx, grid.Ny, grid.Nz, zone.domain_min, zone.dx);
                std::vector<core::SurfaceData> curved = detector.detect(periodic);
                for (core::SurfaceData &link : curved)
                    link.zone_id = 0;
                links.insert(links.end(), curved.begin(), curved.end());
            }
            return links;
        }

        void expect_block_plans_match_global(
            const std::vector<preprocessing::ZoneDescriptor> &zones, const GridSpec &grid,
            const std::vector<domain::BlockDomain> &blocks)
        {
            const domain::GridGeometry global(grid);
            const domain::BlockDomain global_block(0, grid.Nx, grid.Ny, grid.Nz, 0, 0, 0, 0, 0, 0,
                                                   0, grid.per_x, grid.per_y, grid.per_z);
            const std::vector<int16_t> material_ids(zones.size(), 0);
            const auto global_fields =
                preprocessing::preprocess_block(zones, material_ids, global_block, grid);
            const auto global_links =
                global_plan_oracle(zones, global_fields.flag_field,
                                   core::span<const std::uint8_t>(global_fields.solid.data(),
                                                                  global_fields.solid.size()),
                                   grid);
            ASSERT_FALSE(global_links.empty());

            std::size_t total_local_links = 0;
            std::size_t cross_block_links = 0;
            for (const domain::BlockDomain &block : blocks)
            {
                const domain::BlockGeometry geometry(block, global);
                const auto local_fields =
                    preprocessing::preprocess_block(zones, material_ids, block, grid);
                auto plan = preprocessing::build_block_cut_link_plan<Lattice>(
                    zones, local_fields.flag_field,
                    core::span<const std::uint8_t>(local_fields.solid.data(),
                                                   local_fields.solid.size()),
                    block, grid);
                ASSERT_TRUE(plan.ok()) << plan.error;
                total_local_links += plan.links.size();

                std::vector<core::SurfaceData> expected;
                for (const core::SurfaceData &global_link : global_links)
                {
                    const core::LatticeIndex fluid_cell = global.coords(global_link.fluid_idx);
                    if (!geometry.owns_inner(fluid_cell))
                        continue;
                    core::SurfaceData local = global_link;
                    const domain::MemoryLookup fluid_lookup =
                        geometry.to_memory_unwrapped(fluid_cell);
                    ASSERT_TRUE(fluid_lookup.ok());
                    const domain::MemoryLookup wall_lookup =
                        geometry.to_memory(global.coords(global_link.wall_idx));
                    ASSERT_TRUE(wall_lookup.ok());
                    local.fluid_idx = fluid_lookup.index;
                    local.wall_idx = wall_lookup.index;
                    expected.push_back(local);
                }

                ASSERT_EQ(plan.links.size(), expected.size()) << "block " << block.block_id();
                for (std::size_t index = 0; index < expected.size(); ++index)
                {
                    const core::SurfaceData &actual = plan.links[index];
                    const core::SurfaceData &wanted = expected[index];
                    EXPECT_EQ(actual.wall_idx, wanted.wall_idx);
                    EXPECT_EQ(actual.fluid_idx, wanted.fluid_idx);
                    EXPECT_EQ(actual.direction, wanted.direction);
                    EXPECT_EQ(actual.zone_id, wanted.zone_id);
                    EXPECT_EQ(actual.q, wanted.q);
                    EXPECT_EQ(actual.normal, wanted.normal);
                    EXPECT_EQ(actual.area_weight, wanted.area_weight);
                }

                for (const core::SurfaceData &link : plan.links)
                {
                    const core::LatticeIndex wall_cell =
                        geometry.to_global(geometry.from_memory_index(link.wall_idx));
                    if (!geometry.owns_inner(wall_cell))
                        ++cross_block_links;
                }
            }
            EXPECT_EQ(total_local_links, global_links.size());
            EXPECT_GT(cross_block_links, std::size_t(0));
        }

        std::vector<domain::BlockDomain> make_decomposed_blocks(const GridSpec &grid)
        {
            const core::Index inner_x = grid.Nx / 2;
            const core::Index inner_y = grid.Ny / 2;
            std::vector<domain::BlockDomain> blocks;
            blocks.reserve(4);
            for (int row = 0; row < 2; ++row)
            {
                for (int col = 0; col < 2; ++col)
                {
                    const core::Index block_id = static_cast<core::Index>(row * 2 + col);
                    blocks.emplace_back(block_id, inner_x + 2, inner_y + 2, grid.Nz, 1, 1, 0,
                                        static_cast<core::Index>(col) * inner_x,
                                        static_cast<core::Index>(row) * inner_y, 0, 0, grid.per_x,
                                        grid.per_y, grid.per_z);
                }
            }
            return blocks;
        }

        TEST(BlockCutLinkPlan, CurvedSphereMatchesGlobalPlanAcrossBlocks)
        {
            const GridSpec grid = make_grid(12, 12, 8, /*periodic_x=*/false,
                                            /*periodic_y=*/false, /*periodic_z=*/true);
            const auto zones = make_sphere_zones(grid);
            expect_block_plans_match_global(zones, grid, make_decomposed_blocks(grid));
        }

        TEST(BlockCutLinkPlan, StepStaircaseMatchesGlobalPlanAcrossBlocks)
        {
            const GridSpec grid = make_grid(12, 12, 8, /*periodic_x=*/false,
                                            /*periodic_y=*/false, /*periodic_z=*/true);
            const auto zones = make_step_zones(grid);
            expect_block_plans_match_global(zones, grid, make_decomposed_blocks(grid));
        }

        TEST(BlockCutLinkPlan, PeriodicSeamLinksStayInsideHaloMemory)
        {
            const GridSpec grid = make_grid(12, 12, 4, /*periodic_x=*/true,
                                            /*periodic_y=*/true, /*periodic_z=*/true);
            preprocessing::PreprocessingPipeline pipeline;
            pipeline.set_domain(grid.Nx, grid.Ny, grid.Nz, grid.domain_min, grid.dx);
            pipeline.add_zone("background",
                              std::make_shared<preprocessing::BoxIndicator>(
                                  core::Vector<core::real_t, 3>{0, 0, 0},
                                  core::Vector<core::real_t, 3>{12, 12, 4}),
                              NodeFlag::FLUID, "");
            pipeline.add_zone("seam_wall",
                              std::make_shared<preprocessing::BoxIndicator>(
                                  core::Vector<core::real_t, 3>{11, 0, 0},
                                  core::Vector<core::real_t, 3>{12, 12, 4}),
                              NodeFlag::SOLID_BOUNCE_BACK, "BounceBack");
            const auto zones = pipeline.describe_zones();
            expect_block_plans_match_global(zones, grid, make_decomposed_blocks(grid));
        }

        TEST(BlockCutLinkPlan, RejectsWallOutsideBlockMemory)
        {
            const GridSpec grid = make_grid(8, 4, 4);
            preprocessing::PreprocessingPipeline pipeline;
            pipeline.set_domain(grid.Nx, grid.Ny, grid.Nz, grid.domain_min, grid.dx);
            pipeline.add_zone(
                "background",
                std::make_shared<preprocessing::BoxIndicator>(
                    core::Vector<core::real_t, 3>{0, 0, 0}, core::Vector<core::real_t, 3>{8, 4, 4}),
                NodeFlag::FLUID, "");
            pipeline.add_zone(
                "wall",
                std::make_shared<preprocessing::BoxIndicator>(
                    core::Vector<core::real_t, 3>{4, 0, 0}, core::Vector<core::real_t, 3>{5, 4, 4}),
                NodeFlag::SOLID_BOUNCE_BACK, "BounceBack");
            const auto zones = pipeline.describe_zones();
            const std::vector<int16_t> material_ids(zones.size(), 0);
            const domain::BlockDomain block(0, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, false, false, false);
            const auto local_fields =
                preprocessing::preprocess_block(zones, material_ids, block, grid);
            const auto plan = preprocessing::build_block_cut_link_plan<Lattice>(
                zones, local_fields.flag_field,
                core::span<const std::uint8_t>(local_fields.solid.data(),
                                               local_fields.solid.size()),
                block, grid);
            EXPECT_FALSE(plan.ok());
            EXPECT_NE(plan.error.find("halo is too thin"), std::string::npos) << plan.error;
        }

        // halo 厚到让块内存跨过多个周期图像：全局坐标 5、6 在块里各有两个副本，
        // 旧实现按全局坐标找唯一图像会报 Ambiguous。现在链路只由流体格的内区
        // 邻接关系决定，每条链路都应落在正确的那个内存副本上。
        TEST(BlockCutLinkPlan, ThickHaloPeriodicSeamKeepsEveryImage)
        {
            const GridSpec grid = make_grid(8, 8, 4, /*periodic_x=*/true, /*periodic_y=*/true,
                                            /*periodic_z=*/true);
            const domain::GridGeometry global(grid);
            preprocessing::PreprocessingPipeline pipeline;
            pipeline.set_domain(grid.Nx, grid.Ny, grid.Nz, grid.domain_min, grid.dx);
            pipeline.add_zone(
                "background",
                std::make_shared<preprocessing::BoxIndicator>(
                    core::Vector<core::real_t, 3>{0, 0, 0}, core::Vector<core::real_t, 3>{8, 8, 4}),
                NodeFlag::FLUID, "");
            pipeline.add_zone(
                "seam_wall",
                std::make_shared<preprocessing::BoxIndicator>(
                    core::Vector<core::real_t, 3>{5, 0, 0}, core::Vector<core::real_t, 3>{8, 8, 4}),
                NodeFlag::SOLID_BOUNCE_BACK, "BounceBack");
            const auto zones = pipeline.describe_zones();
            const std::vector<int16_t> material_ids(zones.size(), 0);

            // 两个块沿 x 分解，每块内区 4 列、halo 3 列，内存 10 列宽于 8 列的周期域。
            const std::vector<domain::BlockDomain> blocks = {
                domain::BlockDomain(0, 10, 8, 4, 3, 0, 0, 0, 0, 0, 0, true, true, true),
                domain::BlockDomain(1, 10, 8, 4, 3, 0, 0, 4, 0, 0, 0, true, true, true),
            };

            const domain::BlockDomain global_block(0, grid.Nx, grid.Ny, grid.Nz, 0, 0, 0, 0, 0, 0,
                                                   0, true, true, true);
            const auto global_fields =
                preprocessing::preprocess_block(zones, material_ids, global_block, grid);
            const auto global_links =
                global_plan_oracle(zones, global_fields.flag_field,
                                   core::span<const std::uint8_t>(global_fields.solid.data(),
                                                                  global_fields.solid.size()),
                                   grid);
            ASSERT_FALSE(global_links.empty());

            using LinkKey = std::tuple<int, int, int, int, int, int, int>;
            const auto key_of =
                [](const core::LatticeIndex &wall, const core::LatticeIndex &fluid, int direction)
            { return LinkKey{wall.x, wall.y, wall.z, fluid.x, fluid.y, fluid.z, direction}; };

            std::vector<LinkKey> expected;
            expected.reserve(global_links.size());
            for (const core::SurfaceData &link : global_links)
            {
                expected.push_back(key_of(global.coords(link.wall_idx),
                                          global.coords(link.fluid_idx), link.direction));
            }
            std::sort(expected.begin(), expected.end());

            std::vector<LinkKey> actual;
            for (const domain::BlockDomain &block : blocks)
            {
                const domain::BlockGeometry geometry(block, global);
                const auto local_fields =
                    preprocessing::preprocess_block(zones, material_ids, block, grid);
                const auto plan = preprocessing::build_block_cut_link_plan<Lattice>(
                    zones, local_fields.flag_field,
                    core::span<const std::uint8_t>(local_fields.solid.data(),
                                                   local_fields.solid.size()),
                    block, grid);
                ASSERT_TRUE(plan.ok()) << plan.error;
                // 块内存恰好覆盖一个周期且无 halo 时，周期轴的邻居在内存内回绕。
                const auto neighbor = [](int mem, int step, int count, int extent, bool periodic)
                {
                    int value = mem - step;
                    if (value < 0 || value >= count)
                    {
                        if (periodic && count == extent)
                            value = ((value % count) + count) % count;
                    }
                    return value;
                };
                for (const core::SurfaceData &link : plan.links)
                {
                    const core::LatticeIndex fluid_mem = geometry.from_memory_index(link.fluid_idx);
                    const core::LatticeIndex wall_mem = geometry.from_memory_index(link.wall_idx);
                    EXPECT_EQ(wall_mem.x, neighbor(fluid_mem.x, Lattice::c_at(link.direction, 0),
                                                   static_cast<int>(block.nx()),
                                                   static_cast<int>(grid.Nx), grid.per_x));
                    EXPECT_EQ(wall_mem.y, neighbor(fluid_mem.y, Lattice::c_at(link.direction, 1),
                                                   static_cast<int>(block.ny()),
                                                   static_cast<int>(grid.Ny), grid.per_y));
                    EXPECT_EQ(wall_mem.z, neighbor(fluid_mem.z, Lattice::c_at(link.direction, 2),
                                                   static_cast<int>(block.nz()),
                                                   static_cast<int>(grid.Nz), grid.per_z));
                    EXPECT_GE(fluid_mem.x, static_cast<int>(block.inner_x_begin()));
                    EXPECT_LT(fluid_mem.x, static_cast<int>(block.inner_x_end()));
                    actual.push_back(key_of(geometry.to_global(wall_mem),
                                            geometry.to_global(fluid_mem), link.direction));
                }
            }
            std::sort(actual.begin(), actual.end());
            EXPECT_EQ(actual, expected);
        }
    } // namespace
} // namespace opencal
