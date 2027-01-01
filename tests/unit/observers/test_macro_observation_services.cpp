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
    using opencal::test_support::make_macro_block;
    using opencal::test_support::make_plain_block;
    using opencal::test_support::add_macro_distribution;
    using opencal::test_support::fill_macro;
    using opencal::test_support::TestField;
    using opencal::test_support::view_of;

    TEST(ObserverMacroSnapshot, MomentServicesRebuildOncePerStep)
    {
        using Lattice = opencal::core::lattice::D2Q9;
        using Engine = opencal::scheme::HOMEEngine<Lattice>;

        constexpr Index NX = 4, NY = 3;
        constexpr real_t UX = 0.1;

        Engine::grid_t grid;
        grid.nx = static_cast<int>(NX);
        grid.ny = static_cast<int>(NY);
        grid.nz = 1;
        grid.periodic = {true, true, true};

        const std::vector<std::uint8_t> solid(NX * NY, 0);
        const std::vector<opencal::core::SurfaceData> links;

        Engine engine(
            grid, opencal::core::span<const std::uint8_t>(solid.data(), solid.size()),
            opencal::core::span<const opencal::core::SurfaceData>(links.data(), links.size()),
            real_t(1.9));
        engine.initialize(
            [&](int, int, int, auto view, Index idx)
            {
                view.set_rho(idx, real_t(1));
                view.set_u(idx, 0, UX);
                view.set_u(idx, 1, real_t(0));
                for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c)
                    view.set_pi(idx, c, real_t(0));
            });

        std::size_t downloads = 0;
        engine.set_host_sync([&]() { ++downloads; });

        // 外力非零时物理速度 u + F/(2 rho) 与引擎存储的动量速度不同，用来区分
        // 动能/能谱是否真的从含半力修正的宏观快照取数。
        constexpr real_t FORCE_X = real_t(0.4);
        engine.set_body_force(std::array<real_t, 2>{FORCE_X, real_t(0)});
        const real_t U_PHYS = UX + FORCE_X / (real_t(2) * real_t(1));

        opencal::pipeline::moment::MomentObservationServices<Lattice> services(engine, NX * NY, 2,
                                                                               NX, NY, 1);

        const auto first = services.macro(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(first.has_value());
        EXPECT_EQ(services.macro_rebuilds(), 1u);
        EXPECT_NEAR(first->rho(0), 1.0, kTestTolerance);
        EXPECT_NEAR(first->ux(0), U_PHYS, kTestTolerance);
        EXPECT_NEAR(engine.current_view().u(0, 0), UX, kTestTolerance);

        const auto fields = services.field_snapshot(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(fields.has_value());
        EXPECT_EQ(fields->num_components(), 6);
        EXPECT_STREQ(fields->name(0), "rho");
        EXPECT_STREQ(fields->name(1), "ux");
        EXPECT_STREQ(fields->name(3), "pi_xx");
        EXPECT_NEAR(fields->data(0)[0], 1.0, kTestTolerance);
        EXPECT_NEAR(fields->data(1)[0], U_PHYS, kTestTolerance);

        // 缓冲区跨步复用，但读取必须点名步号：别的步或别的层取不到这份数据，
        // 不会把当前步的缓冲区当成历史快照返回。
        ASSERT_TRUE(services.macro_at(0, 0).has_value());
        EXPECT_FALSE(services.macro_at(1, 0).has_value());
        EXPECT_FALSE(services.macro_at(0, 1).has_value());

        // 同一个 (step, parity) 再取两次：命中缓存，不再重建。
        ASSERT_TRUE(services.macro(opencal::observers::MacroRef{0, 0}).has_value());
        ASSERT_TRUE(services.macro(opencal::observers::MacroRef{0, 0}).has_value());
        EXPECT_EQ(services.macro_rebuilds(), 1u);

        // 同一步内的引擎原生量复用宏观快照：动能与能谱 staging 不再各自触发
        // D2H，也不会额外重建宏观场，且速度与快照逐值一致（含半力修正）。
        const double ek = services.kinetic_energy();
        opencal::observers::MomentSpectrumStage stage;
        services.stage_spectrum(stage);
        EXPECT_EQ(downloads, 1u);
        EXPECT_EQ(services.host_syncs(), 1u);
        EXPECT_EQ(services.macro_rebuilds(), 1u);
        EXPECT_NEAR(ek,
                    0.5 * static_cast<double>(NX * NY) * static_cast<double>(U_PHYS) *
                        static_cast<double>(U_PHYS),
                    kTestToleranceMedium);
        ASSERT_TRUE(stage.velocity.size() == static_cast<std::size_t>(NX * NY * 2));
        for (Index i = 0; i < NX * NY; ++i)
            for (int d = 0; d < 2; ++d)
                EXPECT_NEAR(
                    stage.velocity[static_cast<std::size_t>(i) * 2 + static_cast<std::size_t>(d)],
                    first->u(i, d), kTestTolerance);
        EXPECT_NEAR(stage.velocity[0], U_PHYS, kTestTolerance);

        // 引擎推进后步号变化，同步与快照才失效：新步重新物化，旧步的读取随标记
        // 一起被拒绝。
        engine.set_step(engine.step_index() + 1);
        const auto next = services.macro(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(next.has_value());
        EXPECT_EQ(services.macro_rebuilds(), 2u);
        EXPECT_EQ(services.host_syncs(), 2u);
        EXPECT_EQ(downloads, 2u);
        EXPECT_NEAR(next->ux(0), U_PHYS, kTestTolerance);
        EXPECT_TRUE(services.macro_at(1, 0).has_value());
        EXPECT_FALSE(services.macro_at(0, 0).has_value());

        // 同一步内层号（parity）变化同样使旧标记失效：物化新层后旧 (step, parity)
        // 读不到，重建计数再加一。
        engine.storage().set_current_index(1);
        const auto other_layer = services.macro(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(other_layer.has_value());
        EXPECT_EQ(services.macro_rebuilds(), 3u);
        EXPECT_EQ(services.host_syncs(), 3u);
        EXPECT_TRUE(services.macro_at(1, 1).has_value());
        EXPECT_FALSE(services.macro_at(1, 0).has_value());
        EXPECT_FALSE(services.macro_at(0, 0).has_value());
    }

    /// 恢复可能把时钟设回与缓存相同的 (step, parity)：仅凭键相同不能证明快照
    /// 还代表当前内容，恢复入口必须撤销旧标记，下一次读取重建出恢复后的状态。
    TEST(ObserverMacroSnapshot, RestoreInvalidatesSameKeySnapshotCache)
    {
        using Lattice = opencal::core::lattice::D2Q9;
        using Engine = opencal::scheme::HOMEEngine<Lattice>;

        constexpr Index NX = 4, NY = 3;

        Engine::grid_t grid;
        grid.nx = static_cast<int>(NX);
        grid.ny = static_cast<int>(NY);
        grid.nz = 1;
        grid.periodic = {true, true, true};

        const std::vector<std::uint8_t> solid(NX * NY, 0);
        const std::vector<opencal::core::SurfaceData> links;

        auto engine = std::make_unique<Engine>(
            grid, opencal::core::span<const std::uint8_t>(solid.data(), solid.size()),
            opencal::core::span<const opencal::core::SurfaceData>(links.data(), links.size()),
            real_t(1.9));
        Engine *engine_ptr = engine.get();
        engine->initialize(
            [&](int, int, int, auto view, Index idx)
            {
                view.set_rho(idx, real_t(1));
                view.set_u(idx, 0, real_t(0));
                view.set_u(idx, 1, real_t(0));
                for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c)
                    view.set_pi(idx, c, real_t(0));
            });

        opencal::pipeline::PerformanceRegistry perf;
        auto scheme =
            std::make_shared<opencal::scheme::MomentScheme<Lattice>>(std::move(engine), perf);

        opencal::SimulationAssembly sim;
        sim.scheme = scheme;
        auto services =
            std::make_shared<opencal::pipeline::moment::MomentObservationServices<Lattice>>(
                *engine_ptr, NX * NY, 2, NX, NY, 1);
        auto *services_ptr = services.get();
        sim.observation_services = std::move(services);
        sim.driver = std::make_unique<opencal::pipeline::Driver>();

        const auto first = services_ptr->macro(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(first.has_value());
        EXPECT_NEAR(first->rho(0), 1.0, kTestTolerance);
        EXPECT_EQ(services_ptr->macro_rebuilds(), 1u);
        ASSERT_TRUE(services_ptr->macro_at(0, 0).has_value());

        // 模拟恢复把当前层整体换成另一份数据，但步号与层号保持不变。
        auto view = engine_ptr->current_view();
        for (Index i = 0; i < NX * NY; ++i)
            view.set_rho(i, real_t(2.5));
        opencal::pipeline::publish_restored_state(sim, 0, 0);

        EXPECT_FALSE(services_ptr->macro_at(0, 0).has_value());
        const auto restored = services_ptr->macro(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(restored.has_value());
        EXPECT_EQ(services_ptr->macro_rebuilds(), 2u);
        EXPECT_NEAR(restored->rho(0), 2.5, kTestTolerance);
    }

    /// 动能先于宏观场被查询时也必须自行物化快照（含半力修正），随后能谱与
    /// 宏观场查询只命中缓存。
    TEST(ObserverMacroSnapshot, KineticEnergyMaterialisesPhysicalSnapshotFirst)
    {
        using Lattice = opencal::core::lattice::D2Q9;
        using Engine = opencal::scheme::HOMEEngine<Lattice>;

        constexpr Index NX = 3, NY = 2;
        constexpr real_t UX = 0.1;
        constexpr real_t FORCE_X = 0.4;

        Engine::grid_t grid;
        grid.nx = static_cast<int>(NX);
        grid.ny = static_cast<int>(NY);
        grid.nz = 1;
        grid.periodic = {true, true, true};

        const std::vector<std::uint8_t> solid(NX * NY, 0);
        const std::vector<opencal::core::SurfaceData> links;

        Engine engine(
            grid, opencal::core::span<const std::uint8_t>(solid.data(), solid.size()),
            opencal::core::span<const opencal::core::SurfaceData>(links.data(), links.size()),
            real_t(1.9));
        engine.initialize(
            [&](int, int, int, auto view, Index idx)
            {
                view.set_rho(idx, real_t(1));
                view.set_u(idx, 0, UX);
                view.set_u(idx, 1, real_t(0));
                for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c)
                    view.set_pi(idx, c, real_t(0));
            });
        engine.set_body_force(std::array<real_t, 2>{FORCE_X, real_t(0)});
        const real_t U_PHYS = UX + FORCE_X / (real_t(2) * real_t(1));

        std::size_t downloads = 0;
        engine.set_host_sync([&]() { ++downloads; });

        opencal::pipeline::moment::MomentObservationServices<Lattice> services(engine, NX * NY, 2,
                                                                               NX, NY, 1);

        const double ek = services.kinetic_energy();
        EXPECT_EQ(services.macro_rebuilds(), 1u);
        EXPECT_EQ(services.host_syncs(), 1u);
        EXPECT_EQ(downloads, 1u);
        EXPECT_NEAR(ek,
                    0.5 * static_cast<double>(NX * NY) * static_cast<double>(U_PHYS) *
                        static_cast<double>(U_PHYS),
                    kTestToleranceMedium);
        EXPECT_TRUE(services.macro_at(0, 0).has_value());

        opencal::observers::MomentSpectrumStage stage;
        services.stage_spectrum(stage);
        ASSERT_TRUE(stage.velocity.size() == static_cast<std::size_t>(NX * NY * 2));
        EXPECT_NEAR(stage.velocity[0], U_PHYS, kTestTolerance);
        EXPECT_EQ(services.macro_rebuilds(), 1u);
        EXPECT_EQ(services.host_syncs(), 1u);

        const auto snapshot = services.macro(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(snapshot.has_value());
        EXPECT_NEAR(snapshot->ux(0), U_PHYS, kTestTolerance);
        EXPECT_EQ(services.macro_rebuilds(), 1u);
        EXPECT_TRUE(services.macro_at(0, 0).has_value());
        EXPECT_FALSE(services.macro_at(1, 0).has_value());
    }

    // ── 装配期一致性 ─────────────────────────────────────────────────────


    /// 重建中途抛异常：标记在写入前已被撤销，旧步读不到，重建计数不增加。
    /// `macro_at()` 与 `macro_rebuilds()` 查询的正是这两个量。
    TEST(ObserverMacroSnapshot, FailedRebuildLeavesNoUsableSnapshot)
    {
        opencal::pipeline::moment::StepTaggedSnapshot tag;
        tag.complete(7, 1);
        ASSERT_TRUE(tag.matches(7, 1));
        const std::size_t before = tag.rebuilds();

        auto rebuild = [&tag]()
        {
            tag.begin_rebuild();
            throw std::runtime_error("rebuild failed");
            // 异常穿出，complete() 不会执行。
        };
        EXPECT_THROW(rebuild(), std::runtime_error);

        EXPECT_FALSE(tag.matches(7, 1));
        EXPECT_FALSE(tag.matches(8, 0));
        EXPECT_EQ(tag.rebuilds(), before);

        // 后续重建成功也只登记新步：旧步依旧不可读，计数才加一。
        tag.begin_rebuild();
        tag.complete(8, 0);
        EXPECT_TRUE(tag.matches(8, 0));
        EXPECT_FALSE(tag.matches(7, 1));
        EXPECT_EQ(tag.rebuilds(), before + 1);
    }

    /// PDF 服务按（块, 分布）回答：多块多分布时每个槽位必须返回自己的宏观场，
    /// 越界地址返回空而不是退回第 0 块。
    TEST(ObserverMacroSnapshot, PdfServicesAnswerPerBlockAndDistribution)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.push_back(make_macro_block(2, 2));
        sim.blocks.push_back(make_macro_block(2, 2));
        add_macro_distribution(sim.blocks[1]);

        fill_macro(sim.blocks[0], 0, real_t(1.0), real_t(0.1));
        fill_macro(sim.blocks[1], 0, real_t(2.0), real_t(0.2));
        fill_macro(sim.blocks[1], 1, real_t(3.0), real_t(0.3));

        opencal::observers::PdfObservationServices services(sim);

        const auto aux = services.macro(opencal::observers::MacroRef{1, 1});
        ASSERT_TRUE(aux.has_value());
        EXPECT_NEAR(aux->rho(0), 3.0, kTestTolerance);
        EXPECT_NEAR(aux->ux(0), real_t(0.3), kTestTolerance);

        // 全地址入口：第 0 块的第 0 个分布。
        const auto first = services.macro(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(first.has_value());
        EXPECT_NEAR(first->rho(0), 1.0, kTestTolerance);

        const auto fields = services.field_snapshot(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(fields.has_value());
        EXPECT_EQ(fields->num_components(), 4);
        EXPECT_STREQ(fields->name(0), "rho");
        EXPECT_STREQ(fields->name(1), "ux");
        EXPECT_NEAR(fields->data(0)[0], 1.0, kTestTolerance);
        EXPECT_NEAR(fields->data(1)[0], real_t(0.1), kTestTolerance);
        EXPECT_FALSE(services.field_snapshot(opencal::observers::MacroRef{2, 0}).has_value());

        EXPECT_FALSE(services.macro(opencal::observers::MacroRef{2, 0}).has_value());
        EXPECT_FALSE(services.macro(opencal::observers::MacroRef{0, 5}).has_value());
    }

    /// 每个（块, 分布）的视图只构造一次：重复取数命中缓存，不再按名字重查。
    TEST(ObserverMacroSnapshot, PdfServicesBuildEachViewOnce)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.push_back(make_macro_block(2, 2));
        sim.blocks.push_back(make_macro_block(2, 2));
        add_macro_distribution(sim.blocks[1]);

        fill_macro(sim.blocks[0], 0, real_t(1.0), real_t(0.0));
        fill_macro(sim.blocks[1], 0, real_t(1.0), real_t(0.0));
        fill_macro(sim.blocks[1], 1, real_t(1.0), real_t(0.0));

        opencal::observers::PdfObservationServices services(sim);

        ASSERT_TRUE(services.macro(opencal::observers::MacroRef{0, 0}).has_value());
        ASSERT_TRUE(services.macro(opencal::observers::MacroRef{0, 0}).has_value());
        ASSERT_TRUE(services.macro(opencal::observers::MacroRef{1, 0}).has_value());
        ASSERT_TRUE(services.macro(opencal::observers::MacroRef{1, 1}).has_value());
        ASSERT_TRUE(services.macro(opencal::observers::MacroRef{1, 1}).has_value());

        EXPECT_EQ(services.macro_view_builds(), 3u);
        // 三个槽位各物化一次；重复查询命中步标记，不再重建。
        EXPECT_EQ(services.macro_rebuilds(), 3u);
    }

    /// 宏观快照按槽位懒重建：查询一个（块, 分布）只填充它自己，其他块保持未物化。
    TEST(ObserverMacroSnapshot, PdfMacroQueryMaterialisesOnlyRequestedSlot)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.push_back(make_macro_block(2, 2));
        sim.blocks.push_back(make_macro_block(2, 2));
        add_macro_distribution(sim.blocks[1]);

        fill_macro(sim.blocks[0], 0, real_t(1.0), real_t(0.0));
        fill_macro(sim.blocks[1], 0, real_t(1.0), real_t(0.0));
        fill_macro(sim.blocks[1], 1, real_t(1.0), real_t(0.0));

        opencal::observers::PdfObservationServices services(sim);

        ASSERT_TRUE(services.macro(opencal::observers::MacroRef{0, 0}).has_value());
        EXPECT_EQ(services.macro_rebuilds(), 1u);
        EXPECT_TRUE(services.macro_at(0, 0, 0).has_value());
        EXPECT_FALSE(services.macro_at(1, 0, 0).has_value());
        EXPECT_FALSE(services.macro_at(1, 1, 0).has_value());

        ASSERT_TRUE(services.macro(opencal::observers::MacroRef{1, 1}).has_value());
        EXPECT_EQ(services.macro_rebuilds(), 2u);
        // 同一块的另一个分布（dist 0）未被请求，保持未物化；macro_at 按块定位
        // 到该块的 dist 0 槽位。
        EXPECT_FALSE(services.macro_at(1, 0, 0).has_value());
    }

    /// 含 halo 的块：PDF 快照与力矩表示同一契约，halo 节点写零、内区保留。
    TEST(ObserverMacroSnapshot, PdfSnapshotZeroesHaloNodes)
    {
        opencal::SimulationAssembly sim;
        auto block = make_macro_block(4, 4);
        block.has_block_info = true;
        block.info.block = opencal::domain::BlockDomain(0, 4, 4, 1, 1, 1, 0);
        sim.blocks.push_back(std::move(block));
        fill_macro(sim.blocks[0], 0, real_t(2.0), real_t(0.25));

        opencal::observers::PdfObservationServices services(sim);
        const auto snapshot = services.macro(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(snapshot.has_value());
        for (Index y = 0; y < 4; ++y)
            for (Index x = 0; x < 4; ++x)
            {
                const Index n = x + 4 * y;
                const bool inner = x >= 1 && x < 3 && y >= 1 && y < 3;
                if (inner)
                {
                    EXPECT_EQ(snapshot->rho(n), real_t(2));
                    EXPECT_EQ(snapshot->ux(n), real_t(0.25));
                }
                else
                {
                    EXPECT_EQ(snapshot->rho(n), real_t(0));
                    EXPECT_EQ(snapshot->ux(n), real_t(0));
                }
            }
    }

    /// 力矩表示整张网格就是唯一块：只有 (0, 0) 有答案，其它地址为空；同一
    /// (step, parity) 内重复取数命中缓存，不重复重建。
    TEST(ObserverMacroSnapshot, MomentServicesRejectNonZeroAddress)
    {
        using Lattice = opencal::core::lattice::D2Q9;
        using Engine = opencal::scheme::HOMEEngine<Lattice>;

        constexpr Index NX = 3, NY = 2;
        constexpr real_t UX = 0.1;

        Engine::grid_t grid;
        grid.nx = static_cast<int>(NX);
        grid.ny = static_cast<int>(NY);
        grid.nz = 1;
        grid.periodic = {true, true, true};

        const std::vector<std::uint8_t> solid(NX * NY, 0);
        const std::vector<opencal::core::SurfaceData> links;

        Engine engine(
            grid, opencal::core::span<const std::uint8_t>(solid.data(), solid.size()),
            opencal::core::span<const opencal::core::SurfaceData>(links.data(), links.size()),
            real_t(1.9));
        engine.initialize(
            [&](int, int, int, auto view, Index idx)
            {
                view.set_rho(idx, real_t(1));
                view.set_u(idx, 0, UX);
                view.set_u(idx, 1, real_t(0));
                for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c)
                    view.set_pi(idx, c, real_t(0));
            });

        opencal::pipeline::moment::MomentObservationServices<Lattice> services(engine, NX * NY, 2,
                                                                               NX, NY, 1);

        EXPECT_FALSE(services.macro(opencal::observers::MacroRef{1, 0}).has_value());
        EXPECT_FALSE(services.macro(opencal::observers::MacroRef{0, 1}).has_value());
        EXPECT_EQ(services.macro_rebuilds(), 0u);

        const auto snapshot = services.macro(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(snapshot.has_value());
        EXPECT_EQ(services.macro_rebuilds(), 1u);
        EXPECT_NEAR(snapshot->rho(0), 1.0, kTestTolerance);
        EXPECT_NEAR(snapshot->ux(0), UX, kTestTolerance);

        ASSERT_TRUE(services.macro(opencal::observers::MacroRef{0, 0}).has_value());
        EXPECT_EQ(services.macro_rebuilds(), 1u);
    }

    namespace
    {

        using MomentBlockLattice = opencal::core::lattice::D2Q9;
        using MultiBlockEngine = opencal::scheme::HOMEEngine<MomentBlockLattice>;

        constexpr Index kGlobalNx = 4;
        constexpr Index kGlobalNy = 2;
        constexpr Index kGlobalNodes = kGlobalNx * kGlobalNy;
        constexpr real_t kMultiForceX = real_t(0.4);
        constexpr real_t kDensitySlopeX = real_t(0.1);
        constexpr real_t kDensitySlopeY = real_t(0.01);
        constexpr real_t kUxSlopeX = real_t(0.01);
        constexpr real_t kUxSlopeY = real_t(0.02);
        constexpr real_t kUySlopeX = real_t(0.03);
        constexpr real_t kUySlopeY = real_t(0.01);
        constexpr real_t kMultiRelaxationOmega = real_t(1.9);
        constexpr Index kExpectedMemoryIndex = 6;
        constexpr int kWideBlockNx = 6;

        real_t multi_rho(int global_x, int global_y, real_t offset)
        {
            return real_t(1) +
                   (kDensitySlopeX * real_t(global_x) + kDensitySlopeY * real_t(global_y)) + offset;
        }

        real_t multi_ux(int global_x, int global_y, real_t offset)
        {
            return (kUxSlopeX * real_t(global_x + 1) + kUxSlopeY * real_t(global_y)) + offset;
        }

        real_t multi_uy(int global_x, int global_y, real_t offset)
        {
            return (-kUySlopeX * real_t(global_x + 1) + kUySlopeY * real_t(global_y)) + offset;
        }

        /// 两块沿 x 方向划分的 2D 力矩引擎：块内 nx 包含两侧各一层 halo。
        std::unique_ptr<MultiBlockEngine> make_two_block_engine()
        {
            using Block = MultiBlockEngine::block_t;
            std::vector<std::unique_ptr<Block>> blocks;
            for (int local_block_index = 0; local_block_index < 2; ++local_block_index)
            {
                const Index id = (local_block_index == 0) ? Index{0} : Index{3};
                const int nx = static_cast<int>(kGlobalNx / 2) + 2;
                const int ny = static_cast<int>(kGlobalNy);
                const Index ox = (local_block_index == 0) ? Index{0} : kGlobalNx / 2;
                opencal::domain::BlockDomain block_domain(id, nx, ny, 1, 1, 0, 0, ox, 0, 0, 0, true,
                                                          true, true);
                MultiBlockEngine::grid_t grid;
                grid.nx = nx;
                grid.ny = ny;
                grid.nz = 1;
                grid.periodic = {true, true, true};
                std::vector<std::uint8_t> solid(static_cast<std::size_t>(nx * ny), 0);
                std::vector<opencal::core::SurfaceData> links;
                blocks.push_back(std::make_unique<Block>(block_domain, grid, std::move(solid),
                                                         std::move(links), kMultiRelaxationOmega));
            }
            opencal::GridSpec spec;
            spec.Nx = kGlobalNx;
            spec.Ny = kGlobalNy;
            spec.Nz = 1;
            spec.per_x = true;
            spec.per_y = true;
            spec.per_z = true;
            return std::make_unique<MultiBlockEngine>(spec, std::move(blocks), nullptr,
                                                      real_t(1.9));
        }

        void fill_two_block_layer(MultiBlockEngine &engine, int layer, real_t offset)
        {
            for (int local_block_index = 0; local_block_index < engine.num_local_blocks();
                 ++local_block_index)
            {
                auto &blk = engine.block(local_block_index);
                const auto &block_domain = blk.block_domain;
                const opencal::domain::GridGeometry local_geometry(
                    block_domain.nx(), block_domain.ny(), block_domain.nz());
                const opencal::domain::GridGeometry unit_geometry(1, 1, 1);
                const opencal::domain::BlockGeometry block_geometry(block_domain, unit_geometry);
                MultiBlockEngine::view_t view(blk.storage->state(layer));
                for (Index lz = 0; lz < block_domain.nz(); ++lz)
                    for (Index ly = 0; ly < block_domain.ny(); ++ly)
                        for (Index lx = 0; lx < block_domain.nx(); ++lx)
                        {
                            const opencal::core::LatticeIndex memory_cell{
                                static_cast<int>(lx), static_cast<int>(ly), static_cast<int>(lz)};
                            const opencal::core::LatticeIndex global_cell =
                                block_geometry.to_global(memory_cell);
                            const int global_x = global_cell.x;
                            const int global_y = global_cell.y;
                            const Index n = local_geometry.flat_index(memory_cell);
                            view.set_rho(n, multi_rho(global_x, global_y, offset));
                            view.set_u(n, 0, multi_ux(global_x, global_y, offset));
                            view.set_u(n, 1, multi_uy(global_x, global_y, offset));
                            for (int c = 0; c < 3; ++c)
                                view.set_pi(n, c, real_t(0.01 * (c + 1)) + offset);
                        }
            }
        }

    } // namespace

    /// 多块力矩快照：按块回答、halo 写确定零值、动能与能谱在全局格点上与
    /// 解析值逐格一致且不重复累加 halo。
    TEST(ObserverMacroSnapshot, MomentServicesMultiBlockMacroEnergyAndSpectrum)
    {
        auto engine = make_two_block_engine();
        fill_two_block_layer(*engine, 0, real_t(0));
        engine->set_body_force(std::array<real_t, 2>{kMultiForceX, real_t(0)});

        using Services = opencal::pipeline::moment::MomentObservationServices<MomentBlockLattice>;
        Services services(*engine, kGlobalNodes, 2, kGlobalNx, kGlobalNy, 1);

        const auto first = services.macro(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(first.has_value());
        // 按槽位懒重建：查询块 0 只物化块 0，块 1 保持未物化。
        EXPECT_EQ(services.macro_rebuilds(), 1u);
        EXPECT_EQ(services.macro_rebuilds(0), 1u);
        EXPECT_EQ(services.macro_rebuilds(1), 0u);
        EXPECT_EQ(services.macro_rebuilds(2), 0u);

        const auto second = services.macro(opencal::observers::MacroRef{1, 0});
        ASSERT_TRUE(second.has_value());
        EXPECT_EQ(services.macro_rebuilds(), 2u);
        EXPECT_EQ(services.macro_rebuilds(1), 1u);
        EXPECT_FALSE(services.macro(opencal::observers::MacroRef{2, 0}).has_value());
        EXPECT_FALSE(services.macro(opencal::observers::MacroRef{0, 1}).has_value());
        EXPECT_TRUE(services.macro_at(0, 0, 0).has_value());
        EXPECT_TRUE(services.macro_at(1, 0, 0).has_value());
        EXPECT_FALSE(services.macro_at(2, 0, 0).has_value());
        EXPECT_FALSE(services.macro_at(0, 1, 0).has_value());

        double expected_ek = 0.0;
        for (int local_block_index = 0; local_block_index < engine->num_local_blocks();
             ++local_block_index)
        {
            const auto snapshot = services.macro(
                opencal::observers::MacroRef{static_cast<std::size_t>(local_block_index), 0});
            ASSERT_TRUE(snapshot.has_value());
            const auto &block_domain = engine->block(local_block_index).block_domain;
            const opencal::domain::GridGeometry local_geometry(block_domain.nx(), block_domain.ny(),
                                                               block_domain.nz());
            const opencal::domain::GridGeometry unit_geometry(1, 1, 1);
            const opencal::domain::BlockGeometry block_geometry(block_domain, unit_geometry);
            for (Index lz = 0; lz < block_domain.nz(); ++lz)
                for (Index ly = 0; ly < block_domain.ny(); ++ly)
                    for (Index lx = 0; lx < block_domain.nx(); ++lx)
                    {
                        const opencal::core::LatticeIndex memory_cell{
                            static_cast<int>(lx), static_cast<int>(ly), static_cast<int>(lz)};
                        const opencal::core::LatticeIndex global_cell =
                            block_geometry.to_global(memory_cell);
                        const int global_x = global_cell.x;
                        const int global_y = global_cell.y;
                        const Index n = local_geometry.flat_index(memory_cell);
                        const bool inner =
                            lx >= block_domain.inner_x_begin() && lx < block_domain.inner_x_end() &&
                            ly >= block_domain.inner_y_begin() && ly < block_domain.inner_y_end() &&
                            lz >= block_domain.inner_z_begin() && lz < block_domain.inner_z_end();
                        if (!inner)
                        {
                            // halo 不携带有效场值：快照写零，采样/输出只读内区。
                            EXPECT_EQ(snapshot->rho(n), real_t(0));
                            EXPECT_EQ(snapshot->ux(n), real_t(0));
                            EXPECT_EQ(snapshot->uy(n), real_t(0));
                            continue;
                        }
                        const real_t rho = multi_rho(global_x, global_y, real_t(0));
                        const real_t ux = multi_ux(global_x, global_y, real_t(0)) +
                                          kMultiForceX / (real_t(2) * rho);
                        const real_t uy = multi_uy(global_x, global_y, real_t(0));
                        EXPECT_NEAR(snapshot->rho(n), rho, kTestTolerance);
                        EXPECT_NEAR(snapshot->ux(n), ux, kTestTolerance);
                        EXPECT_NEAR(snapshot->uy(n), uy, kTestTolerance);
                        expected_ek +=
                            0.5 * static_cast<double>(rho) *
                            (static_cast<double>(ux) * ux + static_cast<double>(uy) * uy);
                    }
        }
        EXPECT_NEAR(services.kinetic_energy(), expected_ek, kTestToleranceWide);
        EXPECT_EQ(services.macro_rebuilds(), 2u);

        opencal::observers::MomentSpectrumStage stage;
        services.stage_spectrum(stage);
        EXPECT_EQ(stage.nx, kGlobalNx);
        EXPECT_EQ(stage.ny, kGlobalNy);
        EXPECT_EQ(stage.nz, 1u);
        EXPECT_EQ(stage.dim, 2);
        ASSERT_TRUE(stage.velocity.size() == static_cast<std::size_t>(kGlobalNodes * 2));
        for (Index global_y = 0; global_y < kGlobalNy; ++global_y)
            for (Index global_x = 0; global_x < kGlobalNx; ++global_x)
            {
                const real_t rho =
                    multi_rho(static_cast<int>(global_x), static_cast<int>(global_y), real_t(0));
                const real_t ux =
                    multi_ux(static_cast<int>(global_x), static_cast<int>(global_y), real_t(0)) +
                    kMultiForceX / (real_t(2) * rho);
                const real_t uy =
                    multi_uy(static_cast<int>(global_x), static_cast<int>(global_y), real_t(0));
                const Index global = global_x + kGlobalNx * global_y;
                EXPECT_NEAR(stage.velocity[2 * static_cast<std::size_t>(global)], ux,
                            kTestTolerance);
                EXPECT_NEAR(stage.velocity[2 * static_cast<std::size_t>(global) + 1], uy,
                            kTestTolerance);
            }
        EXPECT_EQ(services.macro_rebuilds(), 2u);

        // 两块同时切到另一层：原层标记失效，目标层按块重建一次。
        fill_two_block_layer(*engine, 1, real_t(0.25));
        engine->block(0).storage->set_current_index(1);
        engine->block(1).storage->set_current_index(1);
        const auto advanced = services.macro(opencal::observers::MacroRef{0, 0});
        ASSERT_TRUE(advanced.has_value());
        EXPECT_EQ(services.macro_rebuilds(), 3u);
        EXPECT_EQ(services.macro_rebuilds(0), 2u);
        EXPECT_EQ(services.macro_rebuilds(1), 1u);
        EXPECT_FALSE(services.macro_at(0, 0, 0).has_value());
        EXPECT_TRUE(services.macro_at(0, 0, 1).has_value());
        // 块 1 未被请求，旧层快照仍保持旧标记。
        EXPECT_FALSE(services.macro_at(1, 0, 1).has_value());
        const auto other_block = services.macro(opencal::observers::MacroRef{1, 0});
        ASSERT_TRUE(other_block.has_value());
        EXPECT_EQ(services.macro_rebuilds(), 4u);
        EXPECT_EQ(services.macro_rebuilds(1), 2u);
        EXPECT_TRUE(services.macro_at(1, 0, 1).has_value());
        const auto &block0_domain = engine->block(0).block_domain;
        const opencal::domain::GridGeometry local_geometry0(block0_domain.nx(), block0_domain.ny(),
                                                            block0_domain.nz());
        const Index inner0 = local_geometry0.flat_index(
            opencal::core::LatticeIndex{static_cast<int>(block0_domain.inner_x_begin()),
                                        static_cast<int>(block0_domain.inner_y_begin()),
                                        static_cast<int>(block0_domain.inner_z_begin())});
        EXPECT_NEAR(advanced->rho(inner0), multi_rho(0, 0, real_t(0.25)), kTestTolerance);
        EXPECT_NEAR(advanced->ux(inner0),
                    multi_ux(0, 0, real_t(0.25)) +
                        kMultiForceX / (real_t(2) * multi_rho(0, 0, real_t(0.25))),
                    kTestTolerance);
    }

    /// 同一 rank 上局部块层号不一致时必须一致失败：宏观快照、动能与能谱都
    /// 拒绝混用两层状态，而不是各自读到半份数据。
    TEST(ObserverMacroSnapshot, MomentServicesRejectDisagreeingLocalLayers)
    {
        auto engine = make_two_block_engine();
        fill_two_block_layer(*engine, 0, real_t(0));
        engine->block(0).storage->set_current_index(0);
        engine->block(1).storage->set_current_index(1);

        using Services = opencal::pipeline::moment::MomentObservationServices<MomentBlockLattice>;
        Services services(*engine, kGlobalNodes, 2, kGlobalNx, kGlobalNy, 1);

        EXPECT_THROW(services.macro(opencal::observers::MacroRef{0, 0}), std::logic_error);
        EXPECT_THROW((void)services.kinetic_energy(), std::runtime_error);
        opencal::observers::MomentSpectrumStage stage;
        EXPECT_THROW(services.stage_spectrum(stage), std::runtime_error);
        EXPECT_EQ(stage.velocity.size(), static_cast<std::size_t>(kGlobalNodes * 2));
        EXPECT_EQ(services.macro_rebuilds(), 0u);
    }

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

} // namespace
