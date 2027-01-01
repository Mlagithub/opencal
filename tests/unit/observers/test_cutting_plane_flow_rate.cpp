#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/cutting_plane.hpp>
#include <OpenCAL/observers/enstrophy.hpp>
#include <OpenCAL/observers/flow_rate.hpp>
#include <OpenCAL/observers/kinetic_energy.hpp>
#include <OpenCAL/observers/pdf_observation_services.hpp>
#include <OpenCAL/observers/point_probe.hpp>
#include <OpenCAL/observers/probe_geometry.hpp>
#include <OpenCAL/observers/strouhal_number.hpp>
#include <OpenCAL/observers/time_averaged_field.hpp>
#include <OpenCAL/pipeline/checkpoint.hpp>
#include <OpenCAL/assembly/driver.hpp>
#include <OpenCAL/pipeline/moment/moment_observation_services.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_tolerances.hpp"

#include "test_field_view.hpp"

namespace
{
    using opencal::core::Index;
    using opencal::core::real_t;
    using opencal::domain::AnyFieldView;
    using opencal::domain::MacroFieldView;
    using opencal::observers::LineSpec;
    using opencal::observers::PlaneSpec;
    using opencal::observers::ProbeGeometry;
    using opencal::test_support::TestField;
    using opencal::test_support::make_macro_target;
    using opencal::test_support::view_of;

    TEST(ObserverCuttingPlane, SelectsOneLayerAndClampsPosition)
    {
        constexpr Index NX = 3, NY = 4, NZ = 2;
        TestField field(NX, NY, NZ);
        for (Index i = 0; i < field.num_nodes(); ++i)
        {
            field.rho[i] = 1.0;
            field.ux[i] = static_cast<real_t>(i % NX);
            field.uy[i] = 0.0;
            field.uz[i] = 0.0;
        }
        auto macro = view_of(field, NX, NY, NZ);

        opencal::observers::CuttingPlane observer;
        observer.configure_direct(2, 0, NZ, {make_macro_target(field, NX, NY, NZ)});
        EXPECT_EQ(observer.num_plane_nodes(), NX * NY); // 默认 axis=2

        // 位置越界时钳到最后一层，而不是越界访问
        observer.configure_direct(0, 99, NX, {make_macro_target(field, NX, NY, NZ)});
        EXPECT_EQ(observer.num_plane_nodes(), NY * NZ);

        const auto row = observer.sample_values(0, 0);
        EXPECT_NEAR(row[0], 1.0, kTestTolerance); // 平均密度
        EXPECT_NEAR(row[1], 2.0, kTestTolerance); // 最大速度模 = 最后一列 ix=2
    }

    /// 分解后的两块只能按全局轴长截断切面位置。按各自块范围截断时，低 x 块
    /// 会把同一位置钳到自己的最后一层，平面被拼成两个不同的层。
    TEST(ObserverCuttingPlane, GridGeometryKeepsOnePlaneAcrossBlocks)
    {
        std::vector<opencal::SimulationAssembly::BlockState> blocks;
        for (Index id = 0; id < 2; ++id)
        {
            auto &blk = blocks.emplace_back();
            blk.nx = 16;
            blk.ny = 2;
            blk.nz = 1;
            blk.distributed = true;
            blk.info.block = opencal::domain::BlockDomain(id, blk.nx, blk.ny, blk.nz, 0, 0, 0,
                                                          id * blk.nx, 0, 0);
        }

        const auto grid = std::make_shared<opencal::domain::GridGeometry>(32, 2, 1);
        std::vector<opencal::observers::SampleTarget> targets;
        for (Index i = 0; i < blocks.size(); ++i)
        {
            opencal::observers::SampleTarget target;
            target.block = &blocks[i];
            target.block_index = i;
            target.grid_geometry = grid;
            target.block_geometry =
                opencal::observers::make_block_geometry_handle(blocks[i], *grid);
            targets.push_back(std::move(target));
        }

        opencal::observers::CuttingPlane observer;
        observer.configure_direct(0, 20, 32, std::move(targets));

        // 全平面只有高 x 块在 global_x=20 上的 2 个节点；低 x 块若按 16 截断会
        // 额外贡献 global_x=15 的 2 个节点。
        EXPECT_EQ(observer.num_plane_nodes(), 2u);
    }

    /// 缺视图时仍进入归约并按全局标志作废整次采样；视图恢复后照常采样。
    TEST(ObserverCuttingPlane, MissingViewSkipsSampleAndRecovers)
    {
        constexpr Index NX = 3, NY = 2, NZ = 1;
        TestField field(NX, NY, NZ);
        for (Index i = 0; i < field.num_nodes(); ++i)
        {
            field.rho[i] = 1.0;
            field.ux[i] = 0.5;
        }

        bool available = true;
        opencal::observers::SampleTarget target;
        target.grid_geometry = std::make_shared<opencal::domain::GridGeometry>(NX, NY, NZ);
        target.macro = [&]() -> std::optional<MacroFieldView>
        {
            if (!available)
                return std::nullopt;
            return view_of(field, NX, NY, NZ);
        };

        opencal::observers::CuttingPlane observer;
        observer.configure_direct(0, 0, NX, {target});

        const auto ok = observer.sample_values(0, 0);
        ASSERT_TRUE(ok.size() == 2u);
        EXPECT_NEAR(ok[0], 1.0, kTestTolerance);
        EXPECT_NEAR(ok[1], 0.5, kTestTolerance);

        available = false;
        EXPECT_TRUE(observer.sample_values(0, 0).empty());

        available = true;
        const auto again = observer.sample_values(0, 0);
        ASSERT_TRUE(again.size() == 2u);
        EXPECT_NEAR(again[1], 0.5, kTestTolerance);
    }

    /// 流量观察器缺视图时返回空且不改状态；视图恢复后结果不变。
    TEST(ObserverFlowRate, MissingViewSkipsSampleAndRecovers)
    {
        constexpr Index NX = 2, NY = 2, NZ = 1;
        TestField field(NX, NY, NZ);
        for (Index i = 0; i < field.num_nodes(); ++i)
        {
            field.rho[i] = 1.0;
            field.ux[i] = 0.5;
        }

        bool available = true;
        opencal::observers::SampleTarget target;
        target.grid_geometry = std::make_shared<opencal::domain::GridGeometry>(NX, NY, NZ);
        target.macro = [&]() -> std::optional<MacroFieldView>
        {
            if (!available)
                return std::nullopt;
            return view_of(field, NX, NY, NZ);
        };
        target.nodes = opencal::observers::SamplingView().collect_nodes(
            target, [](int global_x, int, int) { return global_x == 0; });

        opencal::observers::FlowRateObserver observer;
        observer.configure_direct({target});

        const auto ok = observer.sample_values(0, 0);
        ASSERT_TRUE(ok.size() == 2u);
        // x=0 平面上有 NY 个节点，rho=1、ux=0.5、face_area=1。
        EXPECT_NEAR(ok[0], 0.5 * static_cast<real_t>(NY), kTestTolerance);
        EXPECT_NEAR(ok[1], 0.5 * static_cast<real_t>(NY), kTestTolerance);

        available = false;
        EXPECT_TRUE(observer.sample_values(0, 0).empty());

        available = true;
        const auto again = observer.sample_values(0, 0);
        ASSERT_TRUE(again.size() == 2u);
        EXPECT_NEAR(again[0], 0.5 * static_cast<real_t>(NY), kTestTolerance);
    }

    // ── 力矩宏观快照 ─────────────────────────────────────────────────────

    /// 力矩表示没有常驻宏观场，快照必须按 (step, parity) 缓存：同一 interval 上
    /// 挂多个采样 observer 时，同一步内的重复调用只重建一次。
} // namespace
