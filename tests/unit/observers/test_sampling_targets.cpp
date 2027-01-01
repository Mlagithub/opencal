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
#include "temp_dir.hpp"

#include "test_field_view.hpp"
#include "macro_test_helpers.hpp"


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
    using opencal::test_support::view_of;

    constexpr Index kExpectedMemoryIndex = 6;
    constexpr int kWideBlockNx = 6;
    using opencal::test_support::make_macro_block;
    using opencal::test_support::make_plain_block;
    using opencal::test_support::add_macro_distribution;
    using opencal::test_support::fill_macro;
    using opencal::test_support::TestField;
    using opencal::test_support::view_of;

    namespace
    {

        /// 记录被请求地址的服务：用来确认采样入口按目标块号取数，而不是继续用
        /// 装配期缓存的视图。
        struct RecordingServices final : opencal::observers::IObservationServices
        {
            mutable std::vector<opencal::observers::MacroRef> requests;
            /// 返回给采样器的视图；为空时模拟「该地址没有宏观场」。
            std::optional<MacroFieldView> answer;

            std::optional<MacroFieldView> macro(opencal::observers::MacroRef where) const override
            {
                requests.push_back(where);
                return answer;
            }
        };

    } // namespace
    /// 采样目标按块绑定，且每块只绑定一个（块, 分布）地址：两块的入口分别命中
    /// {0,0} 与 {1,0}，取数前不触发服务调用，每个目标只调用一次。
    TEST(ObserverSampling, MakeSampleTargetsBindsOneAddressPerBlock)
    {
        opencal::SimulationAssembly sim;
        sim.global_domain.Nx = 2;
        sim.global_domain.Ny = 2;
        sim.global_domain.Nz = 1;
        sim.blocks.push_back(make_macro_block(2, 2));
        sim.blocks.push_back(make_macro_block(2, 2));

        TestField field(2, 2, 1);
        RecordingServices services;
        services.answer = view_of(field, 2, 2, 1);

        auto targets = opencal::observers::make_sample_targets(sim, services);
        ASSERT_TRUE(targets.size() == 2u);
        EXPECT_TRUE(services.requests.empty());

        for (const auto &target : targets)
            EXPECT_TRUE(opencal::observers::SamplingView().live_macro(target).has_value());

        ASSERT_TRUE(services.requests.size() == 2u);
        EXPECT_EQ(services.requests[0].block, 0u);
        EXPECT_EQ(services.requests[0].distribution, 0u);
        EXPECT_EQ(services.requests[1].block, 1u);
        EXPECT_EQ(services.requests[1].distribution, 0u);
    }

    /// 收敛路径按基线口径回填流体节点：节点表等于各块的 fluid 列表，整块视图
    /// 里的 halo 与固壁不能进入残差统计。
    TEST(ObserverSampling, ConvergenceTargetsBackfillFluidNodes)
    {
        opencal::SimulationAssembly sim;
        sim.global_domain.Nx = 3;
        sim.global_domain.Ny = 2;
        sim.global_domain.Nz = 1;
        sim.blocks.resize(2);
        const std::vector<std::vector<Index>> fluid{{0, 1, 3, 4}, {1, 2, 4, 5}};
        for (std::size_t b = 0; b < sim.blocks.size(); ++b)
        {
            auto &blk = sim.blocks[b];
            blk.nx = 3;
            blk.ny = 2;
            blk.nz = 1;
            blk.index_lists = std::make_shared<opencal::domain::IndexLists>();
            for (Index idx : fluid[b])
                blk.index_lists->add_node(idx, opencal::NodeFlag::FLUID);
        }

        opencal::observers::EmptyObservationServices services;
        auto targets = opencal::observers::make_sample_targets(sim, services);
        ASSERT_TRUE(targets.size() == 2u);
        for (const auto &target : targets)
            EXPECT_TRUE(target.nodes.empty());

        opencal::observers::SamplingView().fill_fluid_nodes(targets);

        // 每个目标的采样节点数等于本块流体节点数（6 个节点里只有 4 个是流体）。
        for (std::size_t b = 0; b < targets.size(); ++b)
        {
            EXPECT_EQ(targets[b].nodes.size(), fluid[b].size());
            EXPECT_EQ(targets[b].nodes, fluid[b]);
        }
    }

    /// 装配目标的宏观场入口在配置期绑定：采样器只调用目标自己的闭包，
    /// 不再有「先看缓存视图、再回退服务」的第二条路径。
    TEST(ObserverSampling, LiveMacroCallsBoundEntryPerBlock)
    {
        TestField field(2, 2, 1);

        opencal::observers::SampleTarget target;
        target.block_index = 7;

        RecordingServices services;
        target.macro = [&services]() { return services.macro(opencal::observers::MacroRef{7, 0}); };

        const auto view = opencal::observers::SamplingView().live_macro(target);
        EXPECT_FALSE(view.has_value());
        ASSERT_TRUE(services.requests.size() == 1u);
        EXPECT_EQ(services.requests.front().block, 7u);
        EXPECT_EQ(services.requests.front().distribution, 0u);

        // 没有绑定入口的目标不再有隐含回退：直接返回空。
        opencal::observers::SampleTarget unbound;
        EXPECT_FALSE(opencal::observers::SamplingView().live_macro(unbound).has_value());
    }

    /// 动能只经服务入口取数：块自身没有常驻宏观视图时仍得到非零动能。
    TEST(ObserverKineticEnergy, ReadsMacroThroughServicesOnly)
    {
        TestField field(2, 2, 1);
        for (Index i = 0; i < field.num_nodes(); ++i)
        {
            field.rho[i] = real_t(1);
            field.ux[i] = real_t(0.25);
        }

        struct FixedViewServices final : opencal::observers::IObservationServices
        {
            std::optional<MacroFieldView> view;
            std::optional<MacroFieldView> macro(opencal::observers::MacroRef where) const override
            {
                if (where.block != 0 || where.distribution != 0)
                    return std::nullopt;
                return view;
            }
        } services;
        services.view = view_of(field, 2, 2, 1);

        // 块只提供几何，没有 distributions，因此没有常驻宏观视图。
        opencal::SimulationAssembly::BlockState block;
        block.nx = 2;
        block.ny = 2;
        block.nz = 1;

        const auto grid = std::make_shared<opencal::domain::GridGeometry>(2, 2, 1);
        opencal::observers::SampleTarget target;
        target.block = &block;
        target.block_index = 0;
        target.grid_geometry = grid;
        target.block_geometry = opencal::observers::make_block_geometry_handle(block, *grid);
        target.macro = [&services]() { return services.macro(opencal::observers::MacroRef{0, 0}); };

        opencal::observers::KineticEnergy observer;
        observer.configure_direct({target});

        const auto ek = observer.sample_values(0, 0);
        ASSERT_TRUE(ek.size() == 1u);
        EXPECT_GT(ek.front(), real_t(0));
        // 4 个节点，rho=1，ux=0.25。
        EXPECT_NEAR(ek.front(), 0.5 * 4.0 * 0.25 * 0.25, kTestTolerance);
    }

    /// 异构块：一块有宏观视图、一块没有。采样器遇到缺视图的块会整次本地
    /// 返回，其他 rank 继续归约就会挂死；装配期必须直接报错。
    TEST(ObserverAssembly, RejectsHeterogeneousBlocksWithoutMacroView)
    {
        opencal::SimulationAssembly sim;
        sim.global_domain.Nx = 2;
        sim.global_domain.Ny = 2;
        sim.global_domain.Nz = 1;
        sim.blocks.push_back(make_macro_block(2, 2));
        sim.blocks.push_back(make_plain_block(2, 2));

        opencal::observers::PdfObservationServices services(sim);
        // 全局域已解析，拒绝只能来自缺宏观视图的块，而不是更早的几何检查。
        try
        {
            opencal::observers::SamplingView().require_macro_views(sim, services);
            ADD_FAILURE() << "a block without a macro view must be rejected";
        }
        catch (const opencal::ConfigValidationFailed &error)
        {
            EXPECT_NE(std::string(error.what()).find("macro view"), std::string::npos)
                << error.what();
        }
    }

    /// 全部块都能取到视图时不得误报。
    TEST(ObserverAssembly, AcceptsBlocksThatAllExposeMacroView)
    {
        opencal::SimulationAssembly sim;
        sim.global_domain.Nx = 3;
        sim.global_domain.Ny = 2;
        sim.global_domain.Nz = 1;
        sim.blocks.push_back(make_macro_block(2, 2));
        sim.blocks.push_back(make_macro_block(3, 1));

        opencal::observers::PdfObservationServices services(sim);
        EXPECT_NO_THROW(opencal::observers::SamplingView().require_macro_views(sim, services));
    }

    /// PDF 服务入口下两块都能取到视图时不得误报；缺一块必须拒绝，否则其余
    /// rank 会继续进入归约而挂死。
    TEST(ObserverAssembly, RejectsMissingBlockThroughPdfServices)
    {
        opencal::SimulationAssembly sim;
        sim.global_domain.Nx = 3;
        sim.global_domain.Ny = 2;
        sim.global_domain.Nz = 1;
        sim.blocks.push_back(make_macro_block(2, 2));
        sim.blocks.push_back(make_macro_block(3, 1));

        opencal::observers::PdfObservationServices services(sim);
        EXPECT_NO_THROW(opencal::observers::SamplingView().require_macro_views(sim, services));

        // 追加一块没有分布的块：它没有宏观场，装配期判定必须失败。
        sim.blocks.push_back(make_plain_block(2, 2));
        try
        {
            opencal::observers::SamplingView().require_macro_views(sim, services);
            ADD_FAILURE() << "a block without a macro view must be rejected";
        }
        catch (const opencal::ConfigValidationFailed &error)
        {
            EXPECT_NE(std::string(error.what()).find("macro view"), std::string::npos)
                << error.what();
        }
    }

    TEST(ObserverSampling, SamplingViewBindsRealGeometryAndReportsLookupStatuses)
    {
        opencal::domain::BlockDomain domain(0, 4, 4, 1, 0, 0, 0, 0, 0, 0, 0, /*per_x=*/true, false,
                                            false);
        opencal::SimulationAssembly sim;
        sim.blocks.resize(1);
        sim.blocks[0].distributed = true;
        sim.blocks[0].info.block = domain;
        const auto grid =
            std::make_shared<opencal::domain::GridGeometry>(4, 4, 1, true, false, false);

        opencal::observers::SampleTarget target;
        target.block = &sim.blocks[0];
        target.grid_geometry = grid;
        target.block_geometry =
            opencal::observers::make_block_geometry_handle(sim.blocks[0], *grid);

        const opencal::observers::SamplingView view;
        EXPECT_EQ(view.box(target), (opencal::domain::BlockGeometry(domain, *grid).memory_box()));
        EXPECT_EQ(view.to_global(target, 0), (opencal::core::LatticeIndex{0, 0, 0}));
        EXPECT_EQ(view.to_global(target, 5), (opencal::core::LatticeIndex{1, 1, 0}));
        EXPECT_THROW(view.to_global(target, 16), ::InvalidArgument);

        const auto found = view.to_local(target, opencal::core::LatticeIndex{2, 1, 0});
        EXPECT_EQ(found.status, opencal::domain::MemoryLookupStatus::Found);
        EXPECT_EQ(found.index, kExpectedMemoryIndex);
        EXPECT_EQ(view.to_local(target, opencal::core::LatticeIndex{0, 4, 0}).status,
                  opencal::domain::MemoryLookupStatus::NotFound);
        EXPECT_EQ(view.collect_inner_nodes(target).size(), std::size_t(16));

        // 超宽块（块宽 6、halo 1）在周期 4 的全局域里对同一全局单元有两个图像。
        opencal::domain::BlockDomain wide_domain(1, kWideBlockNx, 4, 1, 1, 0, 0, 0, 0, 0, 0, true,
                                                 false, false);
        opencal::SimulationAssembly wide_sim;
        wide_sim.blocks.resize(1);
        wide_sim.blocks[0].distributed = true;
        wide_sim.blocks[0].info.block = wide_domain;
        const auto small_grid =
            std::make_shared<opencal::domain::GridGeometry>(4, 4, 1, true, false, false);
        opencal::observers::SampleTarget wide_target;
        wide_target.block = &wide_sim.blocks[0];
        wide_target.grid_geometry = small_grid;
        wide_target.block_geometry =
            opencal::observers::make_block_geometry_handle(wide_sim.blocks[0], *small_grid);
        EXPECT_EQ(view.to_local(wide_target, opencal::core::LatticeIndex{0, 0, 0}).status,
                  opencal::domain::MemoryLookupStatus::Ambiguous);
    }

    TEST(ObserverSampling, PointProbeRejectsAmbiguousPeriodicLookup)
    {
        opencal::domain::BlockDomain wide_domain(1, kWideBlockNx, 4, 1, 1, 0, 0, 0, 0, 0, 0, true,
                                                 false, false);
        opencal::SimulationAssembly sim;
        sim.blocks.resize(1);
        sim.blocks[0].distributed = true;
        sim.blocks[0].info.block = wide_domain;
        sim.blocks[0].info.owner_rank = 0;
        sim.global_domain.Nx = 4;
        sim.global_domain.Ny = 4;
        sim.global_domain.Nz = 1;
        sim.global_domain.per_x = true;

        opencal::Config run_config;
        opencal::preprocessing::PreprocessingResult prep;
        opencal::pipeline::Driver driver;
        opencal::observers::EmptyObservationServices services;
        const auto path = opencal::test_support::make_unique_path("point_probe_ambiguous.csv");
        std::error_code ec;
        std::filesystem::remove(path, ec);
        opencal::pipeline::ObserverFactoryArgs args{
            cfg::View{nullptr}, 1,    path.string(), std::string(), sim,
            run_config,         prep, driver,        services};
        opencal::observers::PointProbe probe;
        EXPECT_THROW(probe.configure_impl(args), opencal::ConfigValidationFailed);
        std::filesystem::remove(path, ec);
    }

} // namespace
