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

#include <OpenCAL/observers/observation_services.hpp>

#include "test_field_view.hpp"
#include "temp_dir.hpp"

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

    TEST(ObserverTimeAverage, MeanAndReynoldsStressFromThreeSamples)
    {
        constexpr Index NX = 2, NY = 2, NZ = 1;
        TestField field(NX, NY, NZ);
        auto macro = view_of(field, NX, NY, NZ);

        opencal::observers::TimeAveragedField observer;
        observer.configure_direct({make_macro_target(field, NX, NY, NZ)}, "");

        // ux = 1, 3, 3：均值 7/3，离差平方和 8/3 → 方差 4/3、k = 2/3
        std::vector<std::vector<real_t>> rows;
        for (real_t value : {1.0, 3.0, 3.0})
        {
            for (Index i = 0; i < field.num_nodes(); ++i)
                field.ux[i] = value;
            rows.push_back(observer.sample_values(0, 0));
        }

        const auto nodes = static_cast<real_t>(field.num_nodes());
        EXPECT_EQ(observer.sample_count(), 3u);

        // 第二个样本之后：方差 2、k = 1/节点，最大应力 2/(n-1) = 2
        EXPECT_NEAR(rows[1][0], 1.0 * nodes, kTestToleranceWide);
        EXPECT_NEAR(rows[1][1], 2.0, kTestToleranceWide);
        EXPECT_NEAR(rows[1][2], 2.0, kTestTolerance);

        // 第三个样本之后：方差 4/3、k = 2/3/节点，最大应力 (8/3)/2 = 4/3
        EXPECT_NEAR(rows[2][0], (2.0 / 3.0) * nodes, kTestToleranceWide);
        EXPECT_NEAR(rows[2][1], 4.0 / 3.0, kTestToleranceWide);
        EXPECT_NEAR(rows[2][2], 3.0, kTestTolerance);
    }

    /// 累加器按块内内存下标分配（含 halo 与包络），而输出只覆盖 target.nodes。
    /// finalize 必须按 nodes 重排成紧凑数组：行数等于自有区节点数，坐标与数值
    /// 来自同一个节点。
    TEST(ObserverTimeAverage, FinalizeCompactsInnerNodes)
    {
        constexpr Index NX = 2, NY = 2, NZ = 1;
        TestField field(NX, NY, NZ);
        for (Index i = 0; i < field.num_nodes(); ++i)
            field.ux[i] = 10.0 + static_cast<real_t>(i);
        auto macro = view_of(field, NX, NY, NZ);

        opencal::observers::TimeAveragedField observer;
        auto target = make_macro_target(field, NX, NY, NZ);
        // 只保留两个自有区节点：累加器仍按体积分配 4 个槽位。
        target.nodes = {1, 3};
        auto dir = opencal::test_support::make_unique_dir("tavg_finalize");
        observer.configure_direct({target}, (dir / "t_").string());

        observer.sample_values(0, 0);
        observer.finalize();

        {
            std::ifstream in(dir / "t_mean_velocity.csv");
            ASSERT_TRUE(in.is_open());
            std::string header, first, second, extra;
            ASSERT_TRUE(static_cast<bool>(std::getline(in, header)));
            ASSERT_TRUE(static_cast<bool>(std::getline(in, first)));
            ASSERT_TRUE(static_cast<bool>(std::getline(in, second)));
            EXPECT_FALSE(static_cast<bool>(std::getline(in, extra)));

            // 节点 1 -> (1,0,0)、ux=11；节点 3 -> (1,1,0)、ux=13。
            EXPECT_EQ(first, "1,0,0,11,0,0");
            EXPECT_EQ(second, "1,1,0,13,0,0");
        }

        // 三个 CSV 都走原子替换：输出目录里不能留下任何临时文件。
        for (const auto &entry : std::filesystem::directory_iterator(dir))
            EXPECT_EQ(entry.path().extension().string(), ".csv") << entry.path();

        std::filesystem::remove_all(dir);
    }

    /// 时间平均的输出布局由生产推导给出：本 rank 两块、其中一块整块只有 halo
    /// （没有自有区节点）时，存活的那块仍带真实块号，多块标记也不因空块消失。
    TEST(ObserverTimeAverage, EmptyBlockKeepsBlockSuffixFromTopology)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(2);
        sim.global_domain.Nx = 4;
        sim.global_domain.Ny = 4;
        sim.global_domain.Nz = 1;
        // 块 5：x 向 4 个自有区节点，y 向 4 个；块 7：nx=2 且 halo=1，自有区为空。
        sim.blocks[0].distributed = true;
        sim.blocks[0].info.block = opencal::domain::BlockDomain(5, 6, 4, 1, 1, 0, 0);
        sim.blocks[1].distributed = true;
        sim.blocks[1].info.block = opencal::domain::BlockDomain(7, 2, 4, 1, 1, 0, 0);
        EXPECT_EQ(sim.blocks[1].domain().num_inner_nodes(), 0u);

        opencal::observers::TimeAveragedField observer;
        observer.configure_direct({}, "out/t_");
        const opencal::observers::EmptyObservationServices services;
        observer.configure_output_layout(sim, services);

        // 空块被跳过采样，但它仍占一个块号：命名不能退化成无块号。
        EXPECT_EQ(observer.output_block_count(), 1u);
        EXPECT_EQ(observer.output_file_name(0, "mean_velocity.csv"),
                  "out/t_mean_velocity_b5.csv");

        // 同一拓扑下把块 7 变成有节点的块：块 5 的名字不能跟着「存活块数」变。
        sim.blocks[1].info.block = opencal::domain::BlockDomain(7, 6, 4, 1, 1, 0, 0);
        EXPECT_EQ(sim.blocks[1].domain().num_inner_nodes(), 16u);
        observer.configure_output_layout(sim, services);
        EXPECT_EQ(observer.output_block_count(), 2u);
        EXPECT_EQ(observer.output_file_name(0, "mean_velocity.csv"),
                  "out/t_mean_velocity_b5.csv");
        EXPECT_EQ(observer.output_file_name(1, "mean_velocity.csv"),
                  "out/t_mean_velocity_b7.csv");
    }

    /// 单块运行的输出名保持既有布局：既没有 rank 也没有块号。
    TEST(ObserverTimeAverage, SingleBlockOutputNameIsUnchanged)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(1);
        sim.global_domain.Nx = 4;
        sim.global_domain.Ny = 4;
        sim.global_domain.Nz = 1;
        sim.blocks[0].nx = 4;
        sim.blocks[0].ny = 4;
        sim.blocks[0].nz = 1;

        opencal::observers::TimeAveragedField observer;
        observer.configure_direct({}, "out/t_");
        const opencal::observers::EmptyObservationServices services;
        observer.configure_output_layout(sim, services);

        EXPECT_EQ(observer.output_block_count(), 1u);
        EXPECT_EQ(observer.output_file_name(0, "mean_velocity.csv"), "out/t_mean_velocity.csv");
    }

    /// 缺视图时整次采样作废且不污染状态：sample_count 与累加器都不变，
    /// 视图恢复后照常累计。
    TEST(ObserverTimeAverage, MissingViewSkipsSampleWithoutPollutingState)
    {
        constexpr Index NX = 2, NY = 2, NZ = 1;
        TestField field(NX, NY, NZ);
        for (Index i = 0; i < field.num_nodes(); ++i)
            field.ux[i] = 1.0;

        bool available = true;
        auto target = make_macro_target(field, NX, NY, NZ);
        target.macro = [&]() -> std::optional<MacroFieldView>
        {
            if (!available)
                return std::nullopt;
            return view_of(field, NX, NY, NZ);
        };

        opencal::observers::TimeAveragedField observer;
        observer.configure_direct({target}, "");

        const auto first = observer.sample_values(0, 0);
        ASSERT_TRUE(first.size() == 3u);
        EXPECT_EQ(observer.sample_count(), 1u);

        available = false;
        const auto skipped = observer.sample_values(1, 0);
        EXPECT_TRUE(skipped.empty());
        EXPECT_EQ(observer.sample_count(), 1u);

        available = true;
        for (Index i = 0; i < field.num_nodes(); ++i)
            field.ux[i] = 3.0;
        const auto second = observer.sample_values(2, 0);
        ASSERT_TRUE(second.size() == 3u);
        EXPECT_EQ(observer.sample_count(), 2u);
        // 两个有效样本 ux = {1, 3}：均值 2，样本方差 (1+1)/(2-1) = 2，
        // 每节点 k = 0.5*2 = 1，四节点共 4；被作废的样本不进入统计。
        EXPECT_NEAR(second[0], 4.0, kTestToleranceWide);
        EXPECT_NEAR(second[2], 2.0, kTestTolerance);
    }

    /// 本 rank 没有累加器（全是空块）不算缺视图：仍参与归约并返回零行，
    /// 不递增样本数。
    TEST(ObserverTimeAverage, EmptyAccumulatorsParticipateAndReturnZero)
    {
        opencal::observers::TimeAveragedField observer;
        observer.configure_direct({}, "");

        const auto row = observer.sample_values(0, 0);
        ASSERT_TRUE(row.size() == 3u);
        EXPECT_NEAR(row[0], 0.0, kTestTolerance);
        EXPECT_NEAR(row[1], 0.0, kTestTolerance);
        EXPECT_NEAR(row[2], 0.0, kTestTolerance);
        EXPECT_EQ(observer.sample_count(), 0u);
    }

} // namespace
