// ============================================================================
//  test_domain_geometry.cpp — 中性几何值类型、全局/块几何与分解拓扑
// ============================================================================

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_forest.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/block_id.hpp>
#include <OpenCAL/domain/cache_blocking.hpp>
#include <OpenCAL/domain/decomposition_topology.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#undef ASSERT_EQ
#undef ASSERT_NE
#undef ASSERT_LT
#undef ASSERT_LE
#undef ASSERT_GT
#undef ASSERT_GE
#undef ASSERT_NEAR

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace core = opencal::core;
namespace domain = opencal::domain;
using core::Index;
using core::LatticeBox;
using core::LatticeIndex;
using opencal::ConfigValidationFailed;
using opencal::lattice_offset;
using opencal::lattice_opposite_direction;
using opencal::LatticeTag;

namespace
{
    constexpr int kExtent = 6;
    domain::BlockDomain make_block(Index id, std::size_t nx, std::size_t ny, std::size_t nz,
                                   int halo_x, int halo_y, int halo_z, std::size_t off_x,
                                   std::size_t off_y, std::size_t off_z)
    {
        return domain::BlockDomain(id, nx, ny, nz, halo_x, halo_y, halo_z, off_x, off_y, off_z, 0,
                                   false, false, false);
    }

    std::vector<domain::BlockDomain> make_split_x_domains()
    {
        std::vector<domain::BlockDomain> blocks;
        blocks.push_back(make_block(0, 4, 2, 1, 1, 0, 0, 0, 0, 0));
        blocks.push_back(make_block(1, 4, 2, 1, 1, 0, 0, 2, 0, 0));
        return blocks;
    }

    template <typename Function> std::string expect_validation_error(Function &&function)
    {
        try
        {
            function();
        }
        catch (const opencal::ConfigValidationFailed &error)
        {
            return error.what();
        }
        catch (const std::exception &error)
        {
            ADD_FAILURE() << "expected ConfigValidationFailed, got: " << error.what();
            return error.what();
        }
        ADD_FAILURE() << "expected ConfigValidationFailed, but no exception was thrown";
        return {};
    }

    TEST(LatticeGeometry, BoxIsHalfOpenAndTriviallyCopyable)
    {
        static_assert(std::is_trivially_copyable_v<LatticeIndex>);
        static_assert(std::is_trivially_copyable_v<LatticeBox>);

        const LatticeBox box{LatticeIndex{2, 1, 0}, LatticeIndex{5, 3, 2}};
        EXPECT_FALSE(box.empty());
        EXPECT_EQ(box.volume(), std::size_t(3 * 2 * 2));
        EXPECT_TRUE(box.contains(LatticeIndex{2, 1, 0}));
        EXPECT_TRUE(box.contains(LatticeIndex{4, 2, 1}));
        EXPECT_FALSE(box.contains(LatticeIndex{5, 2, 1}));
        EXPECT_FALSE(box.contains(LatticeIndex{2, 1, 2}));
        EXPECT_TRUE((LatticeBox{LatticeIndex{1, 1, 1}, LatticeIndex{1, 2, 2}}).empty());
    }

    TEST(GridGeometry, NormalizesTwoDimensionalNzAndDecodesCoordinates)
    {
        opencal::GridSpec spec;
        spec.Nx = 4;
        spec.Ny = 2;
        spec.Nz = 0;
        spec.per_x = true;
        const domain::GridGeometry grid(spec);

        EXPECT_EQ(grid.dims(), (LatticeIndex{4, 2, 1}));
        EXPECT_EQ(grid.box().lo, (LatticeIndex{0, 0, 0}));
        EXPECT_EQ(grid.box().hi, (LatticeIndex{4, 2, 1}));
        EXPECT_EQ(grid.num_nodes(), Index(8));
        EXPECT_TRUE(grid.periodic(0));
        EXPECT_FALSE(grid.periodic(1));
        EXPECT_FALSE(grid.periodic(2));

        EXPECT_EQ(grid.coords(0), (LatticeIndex{0, 0, 0}));
        EXPECT_EQ(grid.coords(1), (LatticeIndex{1, 0, 0}));
        EXPECT_EQ(grid.coords(4), (LatticeIndex{0, 1, 0}));
        EXPECT_EQ(grid.flat_index(LatticeIndex{3, 1, 0}), Index(7));
        EXPECT_EQ(grid.wrap(0, -1), 3);
        EXPECT_EQ(grid.wrap(0, 4), 0);
        EXPECT_EQ(grid.wrap(0, 9), 1);
        EXPECT_EQ(grid.wrap(1, 9), 9);
    }

    TEST(GridGeometry, ThreeDimensionalRoundTripAndValidation)
    {
        const domain::GridGeometry grid(4, 2, 3);
        const LatticeIndex cell{1, 1, 2};
        const Index flat = grid.flat_index(cell);
        EXPECT_EQ(flat, Index(21));
        EXPECT_EQ(grid.coords(flat), cell);

        EXPECT_THROW(domain::GridGeometry(0, 2, 1), std::exception);
        EXPECT_THROW(domain::GridGeometry(4, 0, 1), std::exception);
        EXPECT_THROW(domain::GridGeometry(opencal::kMaxGridExtent + 1, 1, 1), std::exception);
        EXPECT_THROW(domain::GridGeometry(opencal::kMaxGridExtent, opencal::kMaxGridExtent, 5),
                     std::exception);
    }

    TEST(BlockGeometry, MappingAndRoundTripAcrossHalo)
    {
        const auto block = make_block(7, 6, 2, 1, 1, 0, 0, 2, 0, 0);
        const domain::GridGeometry grid(6, 2, 1);
        const domain::BlockGeometry geometry(block, grid);

        EXPECT_EQ(geometry.memory_box(),
                  (LatticeBox{LatticeIndex{0, 0, 0}, LatticeIndex{6, 2, 1}}));
        EXPECT_EQ(geometry.inner_box(), (LatticeBox{LatticeIndex{2, 0, 0}, LatticeIndex{6, 2, 1}}));
        EXPECT_TRUE(geometry.owns_inner(LatticeIndex{2, 0, 0}));
        EXPECT_FALSE(geometry.owns_inner(LatticeIndex{1, 0, 0}));
        EXPECT_FALSE(geometry.owns_inner(LatticeIndex{6, 0, 0}));

        EXPECT_EQ(geometry.to_global(LatticeIndex{1, 0, 0}), (LatticeIndex{2, 0, 0}));
        EXPECT_EQ(geometry.to_global(LatticeIndex{0, 0, 0}), (LatticeIndex{1, 0, 0}));
        EXPECT_EQ(geometry.to_global(LatticeIndex{5, 1, 0}), (LatticeIndex{6, 1, 0}));

        const domain::MemoryLookup lookup = geometry.to_memory(LatticeIndex{2, 0, 0});
        EXPECT_EQ(lookup.status, domain::MemoryLookupStatus::Found);
        EXPECT_TRUE(lookup.ok());
        EXPECT_EQ(lookup.index, geometry.to_memory_index(LatticeIndex{1, 0, 0}));
        EXPECT_EQ(geometry.from_memory_index(lookup.index), (LatticeIndex{1, 0, 0}));

        for (int z = 0; z < 1; ++z)
        {
            for (int y = 0; y < 2; ++y)
            {
                for (int x = 0; x < kExtent; ++x)
                {
                    const LatticeIndex memory_cell{x, y, z};
                    const LatticeIndex global_cell = geometry.to_global(memory_cell);
                    const domain::MemoryLookup mapped = geometry.to_memory(global_cell);
                    ASSERT_EQ(mapped.status, domain::MemoryLookupStatus::Found);
                    EXPECT_EQ(mapped.index, geometry.to_memory_index(memory_cell));
                    EXPECT_EQ(geometry.from_memory_index(mapped.index), memory_cell);
                }
            }
        }

        EXPECT_EQ(geometry.to_memory(LatticeIndex{100, 0, 0}).status,
                  domain::MemoryLookupStatus::NotFound);
        EXPECT_EQ(geometry.to_memory(LatticeIndex{2, 5, 0}).status,
                  domain::MemoryLookupStatus::NotFound);
    }

    TEST(BlockGeometry, PeriodicSeamAndAmbiguousImages)
    {
        const auto seam_block = make_block(0, 4, 2, 1, 1, 0, 0, 0, 0, 0);
        const domain::GridGeometry seam_grid(4, 2, 1, true, false, false);
        const domain::BlockGeometry seam_geometry(seam_block, seam_grid);

        EXPECT_EQ(seam_geometry.to_global(LatticeIndex{0, 0, 0}), (LatticeIndex{3, 0, 0}));
        const domain::MemoryLookup seam = seam_geometry.to_memory(LatticeIndex{3, 0, 0});
        ASSERT_EQ(seam.status, domain::MemoryLookupStatus::Found);
        EXPECT_EQ(seam.index, seam_geometry.to_memory_index(LatticeIndex{0, 0, 0}));

        const auto wide_block = make_block(0, 4, 2, 1, 1, 0, 0, 0, 0, 0);
        const domain::GridGeometry small_grid(2, 2, 1, true, false, false);
        const domain::BlockGeometry wide_geometry(wide_block, small_grid);
        EXPECT_EQ(wide_geometry.to_memory(LatticeIndex{0, 0, 0}).status,
                  domain::MemoryLookupStatus::Ambiguous);
    }

    TEST(BlockGeometry, TransformIsPodAndMatchesMapping)
    {
        const auto block = make_block(7, 4, 2, 1, 1, 0, 0, 0, 0, 0);
        const domain::GridGeometry grid(4, 2, 1, true, false, false);
        const domain::BlockGeometry geometry(block, grid);
        static_assert(std::is_trivially_copyable_v<domain::BlockTransform>);

        const domain::BlockTransform transform = geometry.transform();
        EXPECT_EQ(transform.origin_x, 0);
        EXPECT_EQ(transform.origin_y, 0);
        EXPECT_EQ(transform.origin_z, 0);
        EXPECT_EQ(transform.halo_x, 1);
        EXPECT_EQ(transform.halo_y, 0);
        EXPECT_EQ(transform.halo_z, 0);
        EXPECT_EQ(transform.nx, 4);
        EXPECT_EQ(transform.ny, 2);
        EXPECT_EQ(transform.nz, 1);
        EXPECT_EQ(transform.global_nx, 4);
        EXPECT_EQ(transform.global_ny, 2);
        EXPECT_EQ(transform.global_nz, 1);
        EXPECT_EQ(transform.periodic_mask, std::uint8_t(1));
        EXPECT_FALSE(transform.wraps_within_block(0));

        {
            // No halo and local extent equal to the global extent: local wrap
            // is the global periodic wrap on that axis.
            const auto serial_block = make_block(0, 4, 2, 1, 0, 0, 0, 0, 0, 0);
            const domain::BlockTransform serial_transform =
                domain::BlockGeometry(serial_block, grid).transform();
            EXPECT_TRUE(serial_transform.wraps_within_block(0));
            EXPECT_FALSE(serial_transform.wraps_within_block(1));
        }

        for (int y = 0; y < transform.ny; ++y)
        {
            for (int x = 0; x < transform.nx; ++x)
            {
                const LatticeIndex memory_cell{x, y, 0};
                const LatticeIndex global_cell = geometry.to_global(memory_cell);
                int expected_x = transform.origin_x + memory_cell.x - transform.halo_x;
                if ((transform.periodic_mask & 1u) != 0)
                {
                    expected_x %= 4;
                    if (expected_x < 0)
                        expected_x += 4;
                }
                EXPECT_EQ(global_cell, (LatticeIndex{expected_x, y, 0}));
            }
        }
    }

    TEST(BlockGeometry, ThreeDimensionalMixedPeriodicityAndNegativeOriginTransform)
    {
        const domain::BlockDomain block(11, 6, 5, 4, 1, 1, 1, 2, 3, 4, 0, false, true, true);
        const domain::GridGeometry grid(8, 7, 6, false, true, true);
        const domain::BlockGeometry geometry(block, grid);
        const domain::BlockTransform transform = geometry.transform();
        EXPECT_EQ(transform.origin_x, 2);
        EXPECT_EQ(transform.origin_y, 3);
        EXPECT_EQ(transform.origin_z, 4);
        EXPECT_EQ(transform.halo_x, 1);
        EXPECT_EQ(transform.halo_y, 1);
        EXPECT_EQ(transform.halo_z, 1);
        EXPECT_EQ(transform.nx, 6);
        EXPECT_EQ(transform.ny, 5);
        EXPECT_EQ(transform.nz, 4);
        EXPECT_EQ(transform.global_nx, 8);
        EXPECT_EQ(transform.global_ny, 7);
        EXPECT_EQ(transform.global_nz, 6);
        EXPECT_FALSE(transform.periodic(0));
        EXPECT_TRUE(transform.periodic(1));
        EXPECT_TRUE(transform.periodic(2));
        EXPECT_EQ(transform.periodic_mask, std::uint8_t(6));
        EXPECT_FALSE(transform.wraps_within_block(1));
        EXPECT_FALSE(transform.wraps_within_block(2));

        // 周期轴上的 halo 图像回绕到全局域，非周期轴的图像保持越界坐标。
        EXPECT_EQ(geometry.to_global(LatticeIndex{0, 0, 0}), (LatticeIndex{1, 2, 3}));
        EXPECT_EQ(geometry.to_global(LatticeIndex{5, 4, 3}), (LatticeIndex{6, 6, 0}));

        // 负原点属于合法 POD 取值，内核与设备配置只消费其数值，不做无符号截断。
        domain::BlockTransform negative = transform;
        negative.origin_x = -3;
        negative.origin_y = -1;
        negative.origin_z = -2;
        EXPECT_LT(negative.origin_x, 0);
        EXPECT_EQ(negative.nx, 6);
        EXPECT_TRUE(negative.periodic(2));
        static_assert(std::is_trivially_copyable_v<domain::BlockTransform>);
    }

    TEST(BlockGeometry, RejectsInvalidBlockConfiguration)
    {
        const domain::GridGeometry grid(4, 2, 1);
        // 非法尺寸与 halo 在块域构造期即被拒绝；BlockGeometry 只接受已通过校验的块域，
        // 且只持有引用、不接受临时对象，因此每个用例先具名构造块域。
        EXPECT_THROW(
            {
                const domain::BlockDomain zero_extent = make_block(0, 0, 2, 1, 0, 0, 0, 0, 0, 0);
                const domain::BlockGeometry geometry(zero_extent, grid);
                (void)geometry;
            },
            std::exception);
        EXPECT_THROW(
            {
                const domain::BlockDomain negative_halo = make_block(0, 4, 2, 1, -1, 0, 0, 0, 0, 0);
                const domain::BlockGeometry geometry(negative_halo, grid);
                (void)geometry;
            },
            std::exception);
        EXPECT_THROW(
            {
                const domain::BlockDomain out_of_range_offset =
                    make_block(0, 2, 2, 1, 2, 0, 0, 0, 0, 0);
                const domain::BlockGeometry geometry(out_of_range_offset, grid);
                (void)geometry;
            },
            std::exception);
    }

    TEST(BlockId, StrongIdentityRejectsOutOfRangeLegacyId)
    {
        static_assert(std::is_trivially_copyable_v<domain::BlockId>);
        const domain::BlockId id = domain::BlockId::from_index(7);
        EXPECT_EQ(id.value(), 7u);
        EXPECT_TRUE(id == domain::BlockId(7));
        EXPECT_TRUE(domain::BlockId(3) < id);
        if (sizeof(Index) > sizeof(std::uint32_t))
        {
            const Index too_large =
                static_cast<Index>(std::numeric_limits<std::uint32_t>::max()) + 1;
            EXPECT_THROW(domain::BlockId::from_index(too_large), ::InvalidArgument);
        }
    }

    TEST(BlockId, HashSupportsUnorderedContainers)
    {
        constexpr std::uint32_t kFirstBlock = 4;
        constexpr std::uint32_t kSecondBlock = 9;
        constexpr int kFirstValue = 40;
        constexpr int kSecondValue = 90;
        std::unordered_map<domain::BlockId, int> values;
        values.emplace(domain::BlockId(kFirstBlock), kFirstValue);
        values.emplace(domain::BlockId(kSecondBlock), kSecondValue);
        EXPECT_EQ(values.at(domain::BlockId(kFirstBlock)), kFirstValue);
        EXPECT_EQ(values.at(domain::BlockId(kSecondBlock)), kSecondValue);
        EXPECT_EQ(std::hash<domain::BlockId>{}(domain::BlockId(4)), std::hash<std::uint32_t>{}(4u));
    }

    TEST(GridGeometry, AmrReservedParentChildQueries)
    {
        const domain::GridGeometry grid(8, 8, 8);
        EXPECT_EQ(domain::GridGeometry::refinement_ratio(), 1);
        EXPECT_EQ(grid.parent_coordinate(5), 5);
        const auto range = grid.child_coordinate_range(5);
        EXPECT_EQ(range.first, 5);
        EXPECT_EQ(range.second, 6);
        const core::LatticeIndex parent = grid.parent_cell(LatticeIndex{5, 4, 7});
        EXPECT_EQ(parent, (LatticeIndex{5, 4, 7}));
        const core::LatticeBox children = grid.child_cell_box(LatticeIndex{5, 4, 7});
        EXPECT_EQ(children.lo, (LatticeIndex{5, 4, 7}));
        EXPECT_EQ(children.hi, (LatticeIndex{6, 5, 8}));
        EXPECT_EQ(children.volume(), std::size_t(1));
        EXPECT_THROW(grid.parent_coordinate(5, 2), ConfigValidationFailed);
        EXPECT_THROW(grid.child_coordinate_range(5, 2), ConfigValidationFailed);
        EXPECT_THROW(grid.parent_cell(LatticeIndex{5, 4, 7}, 2), ConfigValidationFailed);
        EXPECT_THROW(grid.child_cell_box(LatticeIndex{5, 4, 7}, 2), ConfigValidationFailed);
    }

    TEST(BlockGeometry, AmrReservedQueriesDelegateToGrid)
    {
        const domain::BlockDomain block(0, 6, 4, 2, 1, 1, 0, 1, 1, 0, 1);
        const domain::GridGeometry grid(8, 8, 8);
        const domain::BlockGeometry geometry(block, grid);
        EXPECT_EQ(geometry.level(), 1);
        EXPECT_EQ(geometry.parent_cell(LatticeIndex{5, 4, 3}), (LatticeIndex{5, 4, 3}));
        const core::LatticeBox children = geometry.child_cell_box(LatticeIndex{5, 4, 3});
        EXPECT_EQ(children.lo, (LatticeIndex{5, 4, 3}));
        EXPECT_EQ(children.hi, (LatticeIndex{6, 5, 4}));
        EXPECT_THROW(geometry.parent_cell(LatticeIndex{5, 4, 3}, 2), ConfigValidationFailed);
        EXPECT_THROW(geometry.child_cell_box(LatticeIndex{5, 4, 3}, 2), ConfigValidationFailed);
    }

    TEST(GridSpec, NumNodesGuardsProductOverflowAndUnsetGrid)
    {
        opencal::GridSpec unset;
        EXPECT_EQ(unset.num_nodes(), 0);
        opencal::GridSpec valid;
        valid.Nx = 4;
        valid.Ny = 3;
        valid.Nz = 2;
        EXPECT_EQ(valid.num_nodes(), 24);
        opencal::GridSpec overflow;
        overflow.Nx = opencal::kMaxGridExtent;
        overflow.Ny = opencal::kMaxGridExtent;
        overflow.Nz = opencal::kMaxGridExtent;
        EXPECT_THROW(overflow.num_nodes(), ConfigValidationFailed);
        constexpr Index kOverflowDivisor = 8;
        opencal::GridSpec three_axis_overflow;
        three_axis_overflow.Nx = 4;
        three_axis_overflow.Ny = 4;
        three_axis_overflow.Nz = std::numeric_limits<Index>::max() / kOverflowDivisor;
        EXPECT_THROW(three_axis_overflow.num_nodes(), ConfigValidationFailed);
    }

    TEST(FaceDirection, RejectsInvalidAxisSignAndOffsets)
    {
        EXPECT_EQ(core::face_direction(0, -1), core::FaceDirection::XNeg);
        EXPECT_EQ(core::face_direction(2, 1), core::FaceDirection::ZPos);
        EXPECT_THROW(core::face_direction(3, 1), ConfigValidationFailed);
        EXPECT_THROW(core::face_direction(-1, 1), ConfigValidationFailed);
        EXPECT_THROW(core::face_direction(0, 0), ConfigValidationFailed);
        EXPECT_THROW(core::face_direction(0, 2), ConfigValidationFailed);
        const auto invalid = static_cast<core::FaceDirection>(6);
        EXPECT_THROW(core::offset(invalid), ConfigValidationFailed);
        EXPECT_THROW(core::axis_of(invalid), ConfigValidationFailed);
        EXPECT_THROW(core::opposite(invalid), ConfigValidationFailed);

        EXPECT_EQ(lattice_offset(LatticeTag::D2Q9, 0), (LatticeIndex{0, 0, 0}));
        EXPECT_THROW(lattice_offset(LatticeTag::D2Q9, -1), ConfigValidationFailed);
        EXPECT_THROW(lattice_offset(LatticeTag::D2Q9, 9), ConfigValidationFailed);
        EXPECT_THROW(lattice_offset(LatticeTag::D3Q19, 19), ConfigValidationFailed);
        EXPECT_THROW(lattice_opposite_direction(LatticeTag::D3Q27, 27), ConfigValidationFailed);
        EXPECT_THROW(lattice_opposite_direction(LatticeTag::D2Q9, -1), ConfigValidationFailed);
    }

    TEST(BlockDomain, RejectsInvalidGeometryAndUsesTypedFaces)
    {
        EXPECT_THROW(domain::BlockDomain(0, 0, 2, 1, 0, 0, 0), ConfigValidationFailed);
        EXPECT_THROW(domain::BlockDomain(0, 4, 2, 1, -1, 0, 0), ConfigValidationFailed);
        EXPECT_THROW(domain::BlockDomain(0, 2, 2, 1, 2, 0, 0), ConfigValidationFailed);
        domain::BlockDomain block(0, 4, 2, 1, 1, 0, 0);
        EXPECT_EQ(block.face_role(core::FaceDirection::XNeg),
                  domain::BlockDomain::FaceRole::Physical);
        block.set_face_role(core::FaceDirection::XNeg,
                            domain::BlockDomain::FaceRole::Communication);
        EXPECT_TRUE(block.is_communication_face(core::FaceDirection::XNeg));
        EXPECT_FALSE(block.is_communication_face(core::FaceDirection::XPos));
    }

    TEST(DecompositionTopology, OwnerLookupMatchesLinearInteriorSearch)
    {
        const auto blocks = make_split_x_domains();
        const domain::GridGeometry grid(4, 2, 1);
        const domain::DecompositionTopology topology = domain::DecompositionTopology::build(
            blocks, std::vector<domain::BlockDomain>{blocks[1]}, {0, 1}, grid);

        EXPECT_EQ(topology.global_block_count(), std::size_t(2));
        EXPECT_EQ(topology.local_block_count(), std::size_t(1));
        EXPECT_EQ(topology.global_owner_rank(0), 0);
        EXPECT_EQ(topology.global_owner_rank(1), 1);
        EXPECT_EQ(topology.local_block(0).block().block_id(), Index(1));
        EXPECT_EQ(topology.local_index_of(domain::BlockId(1)), std::optional<std::size_t>(0));
        EXPECT_EQ(topology.local_index_of(domain::BlockId(0)), std::optional<std::size_t>());
        EXPECT_EQ(topology.global_index_of(domain::BlockId(0)), std::optional<std::size_t>(0));

        std::vector<domain::BlockGeometry> geometries;
        for (const auto &block : blocks)
            geometries.emplace_back(block, grid);
        for (int y = 0; y < 2; ++y)
        {
            for (int x = 0; x < 4; ++x)
            {
                const LatticeIndex cell{x, y, 0};
                const auto owner = topology.owner_of(cell);
                ASSERT_TRUE(owner.has_value());
                std::optional<std::size_t> expected;
                for (std::size_t index = 0; index < geometries.size(); ++index)
                {
                    if (geometries[index].owns_inner(cell))
                    {
                        EXPECT_FALSE(expected.has_value());
                        expected = index;
                    }
                }
                ASSERT_TRUE(expected.has_value());
                EXPECT_EQ(owner->value(), static_cast<std::uint32_t>(blocks[*expected].block_id()));
            }
        }
        EXPECT_EQ(topology.owner_of(LatticeIndex{-1, 0, 0}), std::nullopt);
        EXPECT_EQ(topology.owner_of(LatticeIndex{4, 0, 0}), std::nullopt);
        EXPECT_EQ(topology.owner_of(LatticeIndex{0, 2, 0}), std::nullopt);
    }

    TEST(DecompositionTopology, IndexedOwnerLookupWithMoreThanLeafSize)
    {
        std::vector<domain::BlockDomain> blocks;
        const domain::GridGeometry grid(6, 6, 1);
        Index id = 0;
        for (int block_y = 0; block_y < 3; ++block_y)
        {
            for (int block_x = 0; block_x < 3; ++block_x)
            {
                blocks.push_back(make_block(id++, 4, 4, 1, 1, 1, 0,
                                            static_cast<std::size_t>(2 * block_x),
                                            static_cast<std::size_t>(2 * block_y), 0));
            }
        }
        const domain::DecompositionTopology topology =
            domain::DecompositionTopology::build(blocks, blocks, {}, grid);
        EXPECT_EQ(topology.global_block_count(), std::size_t(9));
        EXPECT_EQ(topology.local_block_count(), std::size_t(9));

        for (int y = 0; y < kExtent; ++y)
        {
            for (int x = 0; x < kExtent; ++x)
            {
                const auto owner = topology.owner_of(LatticeIndex{x, y, 0});
                ASSERT_TRUE(owner.has_value());
                const std::size_t expected_row = static_cast<std::size_t>(y / 2);
                const std::size_t expected_col = static_cast<std::size_t>(x / 2);
                EXPECT_EQ(owner->value(),
                          static_cast<std::uint32_t>(expected_row * 3 + expected_col));
            }
        }
    }

    TEST(DecompositionTopology, PeriodicSeamAndAmbiguousLocalMapping)
    {
        const auto blocks = make_split_x_domains();
        const domain::GridGeometry grid(4, 2, 1, true, false, false);
        const domain::DecompositionTopology topology =
            domain::DecompositionTopology::build(blocks, blocks, {}, grid);

        const domain::MemoryLookup seam = topology.local_block(0).to_memory(LatticeIndex{3, 0, 0});
        ASSERT_EQ(seam.status, domain::MemoryLookupStatus::Found);
        EXPECT_EQ(seam.index, Index(0));

        const auto wide_blocks =
            std::vector<domain::BlockDomain>{make_block(0, 4, 2, 1, 1, 0, 0, 0, 0, 0)};
        const domain::GridGeometry small_grid(2, 2, 1, true, false, false);
        const domain::DecompositionTopology wide_topology =
            domain::DecompositionTopology::build(wide_blocks, wide_blocks, {}, small_grid);
        EXPECT_EQ(wide_topology.local_block(0).to_memory(LatticeIndex{0, 0, 0}).status,
                  domain::MemoryLookupStatus::Ambiguous);
    }

    TEST(DecompositionTopology, ValidatesConstructionInvariants)
    {
        const domain::GridGeometry grid(4, 2, 1);
        const auto blocks = make_split_x_domains();

        std::string error = expect_validation_error(
            [&]() { domain::DecompositionTopology::build({}, blocks, {}, grid); });
        EXPECT_NE(error.find("no global block"), std::string::npos) << error;

        error = expect_validation_error(
            [&]() { domain::DecompositionTopology::build(blocks, {}, {}, grid); });
        EXPECT_NE(error.find("no local block"), std::string::npos) << error;

        std::vector<domain::BlockDomain> duplicate{blocks[0], blocks[0]};
        error = expect_validation_error(
            [&]() { domain::DecompositionTopology::build(duplicate, blocks, {}, grid); });
        EXPECT_NE(error.find("appears more than once"), std::string::npos) << error;

        const auto missing_local = make_block(2, 4, 2, 1, 1, 0, 0, 2, 0, 0);
        error = expect_validation_error(
            [&]() { domain::DecompositionTopology::build(blocks, {missing_local}, {}, grid); });
        EXPECT_NE(error.find("missing from the global block set"), std::string::npos) << error;

        const auto mismatched_local = make_block(1, 5, 2, 1, 1, 0, 0, 2, 0, 0);
        error = expect_validation_error(
            [&]() { domain::DecompositionTopology::build(blocks, {mismatched_local}, {}, grid); });
        EXPECT_NE(error.find("disagrees with the geometry"), std::string::npos) << error;

        error = expect_validation_error(
            [&]() { domain::DecompositionTopology::build(blocks, blocks, {0}, grid); });
        EXPECT_NE(error.find("owner rank list size"), std::string::npos) << error;

        const auto single = std::vector<domain::BlockDomain>{blocks[0]};
        error = expect_validation_error(
            [&]() { domain::DecompositionTopology::build(single, single, {}, grid); });
        EXPECT_NE(error.find("do not cover the global domain"), std::string::npos) << error;

        std::vector<domain::BlockDomain> overlapping{make_block(0, 4, 2, 1, 1, 0, 0, 0, 0, 0),
                                                     make_block(1, 4, 2, 1, 1, 0, 0, 0, 0, 0)};
        error = expect_validation_error(
            [&]() { domain::DecompositionTopology::build(overlapping, overlapping, {}, grid); });
        EXPECT_NE(error.find("overlap"), std::string::npos) << error;

        const auto outside = make_block(0, 4, 2, 1, 1, 0, 0, 4, 0, 0);
        error = expect_validation_error(
            [&]() { domain::DecompositionTopology::build({outside}, {outside}, {}, grid); });
        EXPECT_NE(error.find("outside the global domain"), std::string::npos) << error;
    }

    TEST(DecompositionTopology, ValidatesLocalOwnerAndStorageAgreement)
    {
        const auto blocks = make_split_x_domains();
        const domain::GridGeometry grid(4, 2, 1);
        const std::vector<core::Index> storage{blocks[1].total_nodes()};

        // owner_ranks[1] = 0，本地 rank 1 声称拥有 block 1 时应拒绝。
        std::string error = expect_validation_error(
            [&]()
            {
                domain::DecompositionTopology::build(blocks, {blocks[1]}, {0, 0}, grid, &storage,
                                                     1);
            });
        EXPECT_NE(error.find("owned by rank 0"), std::string::npos) << error;

        // 本地存储节点数与块总节点数不一致时在构造期拒绝。
        const std::vector<core::Index> wrong_storage{blocks[1].total_nodes() + 1};
        error = expect_validation_error(
            [&]()
            {
                domain::DecompositionTopology::build(blocks, {blocks[1]}, {0, 1}, grid,
                                                     &wrong_storage, 1);
            });
        EXPECT_NE(error.find("nodes, expected"), std::string::npos) << error;

        // 存储节点数列表长度与本地块数不一致同样拒绝。
        const std::vector<core::Index> empty_storage;
        error = expect_validation_error(
            [&]()
            {
                domain::DecompositionTopology::build(blocks, {blocks[1]}, {0, 1}, grid,
                                                     &empty_storage, 1);
            });
        EXPECT_NE(error.find("does not match the local block count"), std::string::npos) << error;

        // 合法的本地 rank 与存储尺寸通过，且本地索引保持与全局编号一致。
        const domain::DecompositionTopology topology =
            domain::DecompositionTopology::build(blocks, {blocks[1]}, {0, 1}, grid, &storage, 1);
        EXPECT_EQ(topology.local_block(0).block().block_id(), Index(1));
    }

    TEST(DecompositionTopology, ReportsEarliestOverlapPairFromBvhQuery)
    {
        const domain::GridGeometry grid(4, 2, 1);
        std::vector<domain::BlockDomain> blocks;
        blocks.push_back(make_block(0, 4, 2, 1, 1, 0, 0, 0, 0, 0)); // 内区 [0,2)
        blocks.push_back(make_block(1, 4, 2, 1, 1, 0, 0, 2, 0, 0)); // 内区 [2,4)
        blocks.push_back(make_block(2, 4, 2, 1, 1, 0, 0, 0, 0, 0)); // 与 block 0 重叠
        blocks.push_back(make_block(3, 4, 2, 1, 1, 0, 0, 2, 0, 0)); // 与 block 2 也重叠
        const std::string error = expect_validation_error(
            [&]() { domain::DecompositionTopology::build(blocks, blocks, {}, grid); });
        EXPECT_NE(error.find("ids 0 and 2 overlap"), std::string::npos) << error;
    }

    TEST(BlockForest, FindContainingUsesOwnedInteriorOnly)
    {
        opencal::GridSpec spec;
        spec.Nx = 4;
        spec.Ny = 3;
        spec.Nz = 1;
        domain::BlockForest forest;
        forest.set_global_grid(spec);
        forest.add_block(std::make_shared<domain::BlockDomain>(0, 4, 3, 1, 1, 0, 0, 0, 0, 0, 0,
                                                               false, false, false));
        forest.add_block(std::make_shared<domain::BlockDomain>(1, 4, 3, 1, 1, 0, 0, 2, 0, 0, 0,
                                                               false, false, false));

        ASSERT_NE(forest.find_containing(0, 0, 0), nullptr);
        EXPECT_EQ(forest.find_containing(0, 0, 0)->block_id(), Index(0));
        ASSERT_NE(forest.find_containing(1, 2, 0), nullptr);
        EXPECT_EQ(forest.find_containing(1, 2, 0)->block_id(), Index(0));
        ASSERT_NE(forest.find_containing(2, 0, 0), nullptr);
        EXPECT_EQ(forest.find_containing(2, 0, 0)->block_id(), Index(1));
        EXPECT_EQ(forest.find_containing(3, 2, 0)->block_id(), Index(1));
        EXPECT_EQ(forest.find_containing(-1, 0, 0), nullptr);
        EXPECT_EQ(forest.find_containing(4, 0, 0), nullptr);
        EXPECT_EQ(forest.find_containing(0, 3, 0), nullptr);
    }

    TEST(GridClassifier, ClassifiesPeriodicAndPhysicalEnvelopeCells)
    {
        constexpr int kPeriodicNx = 8;
        constexpr int kPeriodicNy = 6;
        opencal::GridSpec spec;
        spec.Nx = kPeriodicNx;
        spec.Ny = kPeriodicNy;
        spec.Nz = 1;
        spec.per_x = true;
        const domain::BlockDomain block(0, 10, 8, 1, 1, 1, 0, 0, 0, 0, 0, true, false, false);
        const domain::FlagField flags(block.total_nodes());
        const domain::GridClassifier::Result result =
            domain::GridClassifier::classify_points(block, flags, spec);

        EXPECT_EQ(result.num_mpi_halos, Index(12));
        EXPECT_EQ(result.num_physical_envelopes, block.total_nodes() - Index(48) - Index(12));
        EXPECT_EQ(result.flag_field.get_flag(0), opencal::NodeFlag::PHYSICAL_ENVELOPE);

        // 周期 x 的左右 halo 列映射回全局域内，分类为 MPI halo 且不进入流体表。
        const core::Index left_halo = 1 * 10; // (0, 1, 0)
        EXPECT_EQ(result.point_classes[left_halo], opencal::PointClass::MpiHaloCell);
        const core::Index inner = 1 * 10 + 1; // (1, 1, 0)
        EXPECT_EQ(result.point_classes[inner], opencal::PointClass::InteriorPhysical);
        EXPECT_EQ(result.index_lists.fluid().size(), Index(48));
    }

    TEST(GridClassifier, InnerOuterListsUseMortonTileOrder)
    {
        opencal::GridSpec spec;
        spec.Nx = 40;
        spec.Ny = 24;
        spec.Nz = 12;
        const domain::BlockDomain block(0, 40, 24, 12, 0, 0, 0, 0, 0, 0, 0, false, false, false);
        domain::FlagField flags(block.total_nodes());
        const domain::GridGeometry memory_grid(block.nx(), block.ny(), block.nz());
        // 固体障碍让内外点划分同时取决于数组边界和邻居标志，避免只有一层外壳。
        for (core::Index z = 4; z < 8; ++z)
            for (core::Index y = 8; y < 14; ++y)
                for (core::Index x = 15; x < 22; ++x)
                    flags.set_flag(memory_grid.flat_index(core::LatticeIndex{static_cast<int>(x),
                                                                             static_cast<int>(y),
                                                                             static_cast<int>(z)}),
                                   opencal::NodeFlag::SOLID_BOUNCE_BACK);

        domain::GridClassifier::Result classified =
            domain::GridClassifier::classify_points(block, flags, spec);
        domain::GridClassifier::Result row_major = classified;
        domain::GridClassifier::build_inner_outer<core::lattice::D3Q19>(
            row_major, block.nx(), block.ny(), block.nz(), domain::NodeTraversalOrder::RowMajor);
        domain::GridClassifier::Result morton_tile = classified;
        domain::GridClassifier::build_inner_outer<core::lattice::D3Q19>(
            morton_tile, block.nx(), block.ny(), block.nz(),
            domain::NodeTraversalOrder::MortonTile);
        domain::GridClassifier::Result default_order = classified;
        domain::GridClassifier::build_inner_outer<core::lattice::D3Q19>(default_order, block.nx(),
                                                                        block.ny(), block.nz());

        std::vector<core::Index> reference_inner;
        std::vector<core::Index> reference_outer;
        std::vector<std::uint8_t> is_inner(block.total_nodes(), 0);
        std::vector<std::uint8_t> is_outer(block.total_nodes(), 0);
        for (core::Index mem_idx : classified.index_lists.fluid())
        {
            const core::LatticeIndex cell = memory_grid.coords(mem_idx);
            bool all_local = true;
            for (int i = 0; i < core::lattice::D3Q19::Q; ++i)
            {
                const int neighbor_x = cell.x + core::lattice::D3Q19::c[i][0];
                const int neighbor_y = cell.y + core::lattice::D3Q19::c[i][1];
                const int neighbor_z = cell.z + core::lattice::D3Q19::c[i][2];
                if (neighbor_x < 0 || neighbor_x >= static_cast<int>(block.nx()) ||
                    neighbor_y < 0 || neighbor_y >= static_cast<int>(block.ny()) ||
                    neighbor_z < 0 || neighbor_z >= static_cast<int>(block.nz()))
                {
                    all_local = false;
                    break;
                }
                const core::Index neighbor_idx =
                    memory_grid.flat_index(core::LatticeIndex{neighbor_x, neighbor_y, neighbor_z});
                if (domain::is_non_local(classified.point_classes[neighbor_idx]) ||
                    classified.flag_field.get_flag(neighbor_idx) != opencal::NodeFlag::FLUID)
                {
                    all_local = false;
                }
            }
            if (all_local)
            {
                reference_inner.push_back(mem_idx);
                is_inner[mem_idx] = 1;
            }
            else
            {
                reference_outer.push_back(mem_idx);
                is_outer[mem_idx] = 1;
            }
        }

        const domain::BlockShape shape = domain::CacheBlockMapper::optimize(
            block.nx(), block.ny(), block.nz(), 256 * 1024, core::lattice::D3Q19::Q);
        const std::vector<core::Index> traversal = domain::CacheBlockMapper().build_traversal_order(
            block.nx(), block.ny(), block.nz(), shape);
        std::vector<core::Index> expected_inner;
        std::vector<core::Index> expected_outer;
        for (core::Index mem_idx : traversal)
        {
            if (is_inner[mem_idx])
                expected_inner.push_back(mem_idx);
            else if (is_outer[mem_idx])
                expected_outer.push_back(mem_idx);
        }

        auto inner_of = [](const domain::GridClassifier::Result &result)
        {
            const auto nodes = result.index_lists.inner_nodes();
            return std::vector<core::Index>(nodes.begin(), nodes.end());
        };
        auto outer_of = [](const domain::GridClassifier::Result &result)
        {
            const auto nodes = result.index_lists.outer_nodes();
            return std::vector<core::Index>(nodes.begin(), nodes.end());
        };
        const std::vector<core::Index> row_inner = inner_of(row_major);
        const std::vector<core::Index> row_outer = outer_of(row_major);
        const std::vector<core::Index> morton_inner = inner_of(morton_tile);
        const std::vector<core::Index> morton_outer = outer_of(morton_tile);
        ASSERT_FALSE(row_inner.empty());
        ASSERT_FALSE(row_outer.empty());

        EXPECT_EQ(row_inner, reference_inner);
        EXPECT_EQ(row_outer, reference_outer);
        EXPECT_EQ(inner_of(default_order), row_inner);
        EXPECT_EQ(outer_of(default_order), row_outer);
        EXPECT_EQ(morton_inner, expected_inner);
        EXPECT_EQ(morton_outer, expected_outer);
        EXPECT_NE(morton_inner, row_inner);

        std::vector<core::Index> sorted_morton_inner = morton_inner;
        std::vector<core::Index> sorted_row_inner = row_inner;
        std::sort(sorted_morton_inner.begin(), sorted_morton_inner.end());
        std::sort(sorted_row_inner.begin(), sorted_row_inner.end());
        EXPECT_EQ(sorted_morton_inner, sorted_row_inner);

        std::vector<core::Index> sorted_morton_outer = morton_outer;
        std::vector<core::Index> sorted_row_outer = row_outer;
        std::sort(sorted_morton_outer.begin(), sorted_morton_outer.end());
        std::sort(sorted_row_outer.begin(), sorted_row_outer.end());
        EXPECT_EQ(sorted_morton_outer, sorted_row_outer);
    }

    TEST(GridClassifier, InnerNodesOnlyReadLocalFluidNeighbours)
    {
        opencal::GridSpec spec;
        spec.Nx = 8;
        spec.Ny = 6;
        spec.Nz = 1;
        spec.per_x = true;
        const domain::BlockDomain block(0, 10, 8, 1, 1, 1, 0, 0, 0, 0, 0, true, false, false);
        domain::FlagField flags(block.total_nodes());
        const domain::GridGeometry memory_grid(block.nx(), block.ny(), block.nz());
        const core::Index solid_node = memory_grid.flat_index(core::LatticeIndex{4, 4, 0});
        flags.set_flag(solid_node, opencal::NodeFlag::SOLID_BOUNCE_BACK);

        domain::GridClassifier::Result result =
            domain::GridClassifier::classify_points(block, flags, spec);
        domain::GridClassifier::build_inner_outer<core::lattice::D2Q9>(result, block.nx(),
                                                                       block.ny(), block.nz());

        EXPECT_FALSE(result.index_lists.inner_nodes().empty());
        for (core::Index idx : result.index_lists.inner_nodes())
        {
            for (int q = 0; q < core::lattice::D2Q9::Q; ++q)
            {
                const auto neighbor = memory_grid.neighbor_index<core::lattice::D2Q9>(idx, q);
                ASSERT_TRUE(neighbor.has_value());
                EXPECT_EQ(result.point_classes[*neighbor], opencal::PointClass::InteriorPhysical);
                EXPECT_EQ(result.flag_field.get_flag(*neighbor), opencal::NodeFlag::FLUID);
            }
        }

        const core::Index wall_neighbor = memory_grid.flat_index(core::LatticeIndex{3, 4, 0});
        const auto outer = result.index_lists.outer_nodes();
        EXPECT_NE(std::find(outer.begin(), outer.end(), wall_neighbor), outer.end());
    }

    TEST(GridClassifier, TwoDimensionalNonPeriodicBlockKeepsEnvelopeOutOfFluidList)
    {
        opencal::GridSpec spec;
        spec.Nx = 2;
        spec.Ny = 2;
        spec.Nz = 1;
        const domain::BlockDomain block(0, 4, 4, 1, 1, 1, 0, 0, 0, 0, 0, false, false, false);
        const domain::FlagField flags(block.total_nodes());
        const domain::GridClassifier::Result result =
            domain::GridClassifier::classify_points(block, flags, spec);
        EXPECT_EQ(result.num_mpi_halos, Index(0));
        EXPECT_EQ(result.num_physical_envelopes, block.total_nodes() - Index(4));
        EXPECT_EQ(result.index_lists.fluid().size(), Index(4));
        EXPECT_EQ(result.flag_field.get_flag(0), opencal::NodeFlag::PHYSICAL_ENVELOPE);
    }
} // namespace
