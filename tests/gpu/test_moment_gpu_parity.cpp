// ============================================================================
//  test_moment_gpu_parity.cpp — 设备侧 moment 两段式内核与 CPU 的对拍
// ============================================================================
//
//  S1 的验收：周期域上，GPU（collide + gather_tile）必须逐步跟随 CPU 的
//  MemoryRelaxationKernel。参考实现显式关掉 SIMD，走标量节点循环，因为
//  GPU 内核是标量形态逐表达式对齐的。
//
//  容差（按 S1 冻结方案）：
//    单步        最大绝对误差 < 1e-13
//    100 步      相对 L2      < 1e-10
//    GPU vs GPU  逐位一致
//
//  没有 CUDA 构建、或机器上没有可用设备时，enable_gpu() 返回 false，
//  用例以 SKIP 结束而不是失败。

#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/pipeline/checkpoint.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/pipeline/moment/moment_block_projector.hpp>
#include <OpenCAL/pipeline/moment/moment_halo_exchange.hpp>
#include <OpenCAL/pipeline/moment_block.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace opencal
{
    namespace
    {

        constexpr core::real_t kOmega = 1.9;
        constexpr double kU0 = 0.05;
        constexpr double kPi = 3.14159265358979323846;
        constexpr double kZAmplitudeScale = 0.5;
        constexpr double kSinusoidSlope = 0.005;
        constexpr double kModulationDepth = 0.1;
        constexpr double kCrossSlope = 0.05;

        template <class Lattice> using Engine = scheme::HOMEEngine<Lattice>;

        /// 周期域上的 Taylor-Green 初值。2D 与 3D 共用一套写点逻辑。
        template <class Lattice>
        std::unique_ptr<Engine<Lattice>> make_tgv(int n, int order, bool use_simd)
        {
            constexpr int dim = Lattice::D;
            const int nz = dim == 3 ? n : 1;

            typename Engine<Lattice>::grid_t grid;
            grid.nx = n;
            grid.ny = n;
            grid.nz = nz;
            grid.periodic = {true, true, dim == 3};

            const core::Index nodes = static_cast<core::Index>(n) * n * nz;
            std::vector<std::uint8_t> solid(nodes, 0);
            std::vector<core::SurfaceData> links;

            auto sim = std::make_unique<Engine<Lattice>>(grid, solid, links, kOmega);
            sim->kernel().set_reconstruction_order(order);
            sim->kernel().set_use_simd(use_simd);

            sim->initialize(
                [n](int global_x, int global_y, int global_z, auto view, core::Index idx)
                {
                    const double x = 2.0 * kPi * (global_x + 0.5) / n;
                    const double y = 2.0 * kPi * (global_y + 0.5) / n;
                    const double z = 2.0 * kPi * (global_z + 0.5) / n;

                    view.set_rho(idx, 1.0);
                    if constexpr (dim == 2)
                    {
                        view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y));
                        view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y));
                    }
                    else
                    {
                        view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y) * std::cos(z));
                        view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y) * std::cos(z));
                        view.set_u(idx, 2, 0.0);
                    }
                    for (int c = 0; c < opencal::representation::moment::MomentLayout<dim>::n_pi;
                         ++c)
                        view.set_pi(idx, c, 0.0);
                });
            return sim;
        }

        /// 一个完整时间步，与 MomentScheme 的 schedule 同序。
        template <class Lattice> void step(Engine<Lattice> &sim)
        {
            sim.begin_step();
            sim.collide_emit_pass();
            sim.exchange_begin();
            sim.exchange_end();
            sim.stream_commit_pass();
            sim.commit_force();
            sim.swap_stage();
        }

        template <class Lattice> void run(Engine<Lattice> &sim, int steps)
        {
            for (int s = 0; s < steps; ++s)
                step(sim);
        }

        struct Diff
        {
            double max_abs = 0.0;
            double rel_l2 = 0.0;
        };

        /// 逐分量比较两层当前状态（rho / u / Pi），给出最大绝对差与相对 L2。
        template <class Lattice> Diff compare_states(Engine<Lattice> &lhs, Engine<Lattice> &rhs)
        {
            lhs.sync_to_host();
            rhs.sync_to_host();

            auto a = lhs.current_view();
            auto b = rhs.current_view();
            const core::Index n = a.num_nodes();

            double max_abs = 0.0;
            double num = 0.0;
            double den = 0.0;
            auto acc = [&](double va, double vb)
            {
                const double d = va - vb;
                max_abs = std::max(max_abs, std::fabs(d));
                num += d * d;
                den += vb * vb;
            };

            for (core::Index i = 0; i < n; ++i)
            {
                acc(a.rho(i), b.rho(i));
                for (int d = 0; d < Lattice::D; ++d)
                    acc(a.u(i, d), b.u(i, d));
                for (int c = 0; c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                     ++c)
                    acc(a.pi(i, c), b.pi(i, c));
            }

            Diff out;
            out.max_abs = max_abs;
            out.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
            return out;
        }

        /// 一份 CPU 参考（标量节点循环）。
        template <class Lattice>
        std::unique_ptr<Engine<Lattice>> make_cpu_reference(int n, int order)
        {
            return make_tgv<Lattice>(n, order, /*use_simd=*/false);
        }

    } // namespace

    // ============================================================================
    //  单步：最大绝对误差
    // ============================================================================

    TEST(MomentGpuParity, SingleStepMatchesCpuCentralMomentOrder3)
    {
        using Lattice = core::lattice::D3Q19;

        auto cpu = make_cpu_reference<Lattice>(16, 3);
        auto gpu = make_tgv<Lattice>(16, 3, /*use_simd=*/true);

        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        // 先让 Pi 从零长起来（compression-free TGV 的平衡态 Pi 为零），
        // 这样单步对拍同时覆盖 Pi 的松弛与三阶重构项。
        run(*cpu, 2);
        run(*gpu, 2);

        step(*cpu);
        step(*gpu);

        const Diff diff = compare_states(*cpu, *gpu);
        std::printf("[parity] 单步：max|Δ| = %.3e\n", diff.max_abs);
        EXPECT_LT(diff.max_abs, 1e-13) << "单步最大绝对误差 " << diff.max_abs;
    }

    // ============================================================================
    //  100 步：相对 L2
    // ============================================================================

    TEST(MomentGpuParity, HundredStepsMatchesCpuCentralMomentOrder3)
    {
        using Lattice = core::lattice::D3Q19;

        auto cpu = make_cpu_reference<Lattice>(32, 3);
        auto gpu = make_tgv<Lattice>(32, 3, /*use_simd=*/true);

        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*cpu, 100);
        run(*gpu, 100);

        const Diff diff = compare_states(*cpu, *gpu);
        std::printf("[parity] 100 步：rel L2 = %.3e，max|Δ| = %.3e\n", diff.rel_l2, diff.max_abs);
        EXPECT_LT(diff.rel_l2, 1e-10)
            << "100 步相对 L2 " << diff.rel_l2 << "，最大绝对误差 " << diff.max_abs;
    }

    TEST(MomentGpuParity, BgkOrder2MatchesCpu)
    {
        using Lattice = core::lattice::D3Q19;

        auto cpu = make_cpu_reference<Lattice>(16, 2);
        auto gpu = make_tgv<Lattice>(16, 2, /*use_simd=*/true);

        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*cpu, 50);
        run(*gpu, 50);

        const Diff diff = compare_states(*cpu, *gpu);
        std::printf("[parity] BGK/order2 50 步：max|Δ| = %.3e\n", diff.max_abs);
        EXPECT_LT(diff.max_abs, 1e-13) << "BGK/order2 最大绝对误差 " << diff.max_abs;
    }

    TEST(MomentGpuParity, TwoDimensionalLatticeMatchesCpu)
    {
        using Lattice = core::lattice::D2Q9;

        auto cpu = make_cpu_reference<Lattice>(32, 3);
        auto gpu = make_tgv<Lattice>(32, 3, /*use_simd=*/true);

        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*cpu, 20);
        run(*gpu, 20);

        const Diff diff = compare_states(*cpu, *gpu);
        std::printf("[parity] D2Q9/order3 20 步：max|Δ| = %.3e\n", diff.max_abs);
        EXPECT_LT(diff.max_abs, 1e-13) << "D2Q9 最大绝对误差 " << diff.max_abs;
    }

    // ============================================================================
    //  设备内部可重复：两次相同的设备运行逐位一致
    // ============================================================================

    /// 把源引擎同步后的宿主两层原样拷进目标引擎：模拟断点文件保存后再读入
    /// 新装配的宿主存储，目标设备尚未上传。
    template <class Lattice>
    void copy_host_layers(Engine<Lattice> &source, Engine<Lattice> &destination)
    {
        auto copy_storage = [](const auto &from, auto &to)
        {
            for (core::Index c = 0; c < from.num_components(); ++c)
            {
                const auto *a = from.component(c);
                auto *b = to.component(c);
                std::copy(a, a + from.padded_nodes(), b);
            }
        };
        source.sync_to_host();
        auto &s = source.storage();
        auto &d = destination.storage();
        for (int layer = 0; layer < 2; ++layer)
        {
            copy_storage(s.state(layer).macro, d.state(layer).macro);
            copy_storage(s.state(layer).pi, d.state(layer).pi);
        }
    }

    template <class Lattice> void expect_restored_run_matches(int restore_step, int total_steps)
    {
        auto reference = make_tgv<Lattice>(12, 3, /*use_simd=*/true);
        auto restored = make_tgv<Lattice>(12, 3, /*use_simd=*/true);

        std::string error;
        if (!reference->enable_gpu(error))
            GTEST_SKIP() << error;
        if (!restored->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*reference, restore_step);
        copy_host_layers(*reference, *restored);

        pipeline::PerformanceRegistry perf;
        scheme::MomentScheme<Lattice> scheme(std::move(restored), perf);
        scheme.set_clock(static_cast<core::Index>(restore_step), restore_step & 1);
        scheme.state_restored();
        EXPECT_EQ(scheme.current_parity(), restore_step & 1);

        pipeline::Driver driver;
        driver.set_clock(static_cast<core::Index>(restore_step), restore_step & 1);
        while (scheme.step_index() < static_cast<core::Index>(total_steps))
            driver.execute_step(scheme);

        run(*reference, total_steps - restore_step);
        const Diff diff = compare_states(*reference, scheme.engine());
        EXPECT_EQ(diff.max_abs, 0.0) << "restore at step " << restore_step << " diverged from the "
                                     << "uninterrupted run (max|Δ|=" << diff.max_abs << ")";
        EXPECT_EQ(scheme.step_index(), static_cast<core::Index>(total_steps));
        EXPECT_EQ(scheme.current_parity(), total_steps & 1);
    }

    TEST(MomentGpuParity, RestoreOnOddStepMatchesUninterruptedRun)
    {
        expect_restored_run_matches<core::lattice::D3Q19>(5, 12);
    }

    TEST(MomentGpuParity, RestoreOnEvenStepMatchesUninterruptedRun)
    {
        expect_restored_run_matches<core::lattice::D3Q19>(6, 12);
    }

    /// 挂载设备引擎时宿主可能停在非 0 层：设备层号必须跟随宿主当前层，否则
    /// 首次上传与碰撞会读错层并覆盖另一层。
    TEST(MomentGpuParity, EnableGpuAlignsParityWithCurrentHostLayer)
    {
        using Lattice = core::lattice::D3Q19;

        auto cpu = make_tgv<Lattice>(12, 3, /*use_simd=*/false);
        auto gpu = make_tgv<Lattice>(12, 3, /*use_simd=*/true);

        const auto fill_layers = [](Engine<Lattice> &sim, double scale)
        {
            auto &storage = sim.storage();
            constexpr int n_pi = representation::moment::MomentLayout<Lattice::D>::n_pi;
            for (int layer = 0; layer < 2; ++layer)
            {
                typename Engine<Lattice>::view_t view(storage.state(layer));
                for (core::Index i = 0; i < view.num_nodes(); ++i)
                {
                    const double f = 1.0 + 0.01 * scale * (layer + 1);
                    view.set_rho(i, f);
                    for (int d = 0; d < Lattice::D; ++d)
                        view.set_u(i, d, 0.02 * scale * (layer + 1) * (d + 1));
                    for (int c = 0; c < n_pi; ++c)
                        view.set_pi(i, c, 0.001 * scale * (layer + 1) * (c + 1));
                }
            }
        };
        fill_layers(*cpu, 1.0);
        fill_layers(*gpu, 1.0);
        cpu->storage().set_current_index(1);
        gpu->storage().set_current_index(1);

        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        step(*cpu);
        step(*gpu);
        EXPECT_EQ(gpu->current_parity(), cpu->current_parity());
        const Diff diff = compare_states(*cpu, *gpu);
        EXPECT_LT(diff.max_abs, 1e-13)
            << "distance from the CPU run on the restored layer " << diff.max_abs;
    }

    /// 同一 (step, parity) 内重复同步不得再整层回写：观察器与检查点同命中时
    /// 第二次请求直接复用已取回的数据；步推进或恢复置脏后必须重新取回。
    TEST(MomentGpuParity, SyncToHostSkipsRepeatedDownloadWithinStep)
    {
        using Lattice = core::lattice::D3Q19;

        auto gpu = make_tgv<Lattice>(12, 3, /*use_simd=*/true);
        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*gpu, 3);
        gpu->sync_to_host();
        const core::real_t reference = gpu->current_view().rho(0);

        // 改写宿主副本而不改变 (step, parity)：只有去重生效时第二次同步才会
        // 保留这个值；若重复回写则会被设备上的旧值覆盖。
        const core::real_t sentinel = reference + 123.0;
        gpu->current_view().set_rho(0, sentinel);
        gpu->sync_to_host();
        EXPECT_EQ(gpu->current_view().rho(0), sentinel);

        // 推进到下一步后步号与层号变化，缓存失效，必须重新取回设备状态并丢掉
        // 宿主副本上的哨兵值。
        step(*gpu);
        gpu->sync_to_host();
        EXPECT_LT(std::fabs(gpu->current_view().rho(0) - reference), 1.0);
        EXPECT_NE(gpu->current_view().rho(0), sentinel);
    }

    TEST(MomentGpuParity, TwoDeviceRunsAreBitwiseIdentical)
    {
        using Lattice = core::lattice::D3Q19;

        auto first = make_tgv<Lattice>(16, 3, /*use_simd=*/true);
        auto second = make_tgv<Lattice>(16, 3, /*use_simd=*/true);

        std::string error;
        if (!first->enable_gpu(error))
            GTEST_SKIP() << error;
        if (!second->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*first, 20);
        run(*second, 20);

        first->sync_to_host();
        second->sync_to_host();

        auto a = first->current_view();
        auto b = second->current_view();
        for (core::Index i = 0; i < a.num_nodes(); ++i)
        {
            // 逐位比较：ASSERT_EQ 会被 assertor 的同名三参宏抢走，这里用
            // ASSERT_TRUE 直接比。
            const double ra = a.rho(i);
            const double rb = b.rho(i);
            ASSERT_TRUE(ra == rb);
            for (int d = 0; d < Lattice::D; ++d)
            {
                const double ua = a.u(i, d);
                const double ub = b.u(i, d);
                ASSERT_TRUE(ua == ub);
            }
            for (int c = 0; c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                 ++c)
            {
                const double pa = a.pi(i, c);
                const double pb = b.pi(i, c);
                ASSERT_TRUE(pa == pb);
            }
        }
    }

    // ============================================================================
    //  S1 明确拒绝的几何/规则
    // ============================================================================

    TEST(MomentGpuParity, AcceptsNonPeriodicDomain)
    {
        using Lattice = core::lattice::D3Q19;

        typename Engine<Lattice>::grid_t grid;
        grid.nx = 8;
        grid.ny = 8;
        grid.nz = 8;
        grid.periodic = {true, true, false};
        std::vector<std::uint8_t> solid(8 * 8 * 8, 0);
        std::vector<core::SurfaceData> links;

        Engine<Lattice> sim(grid, solid, links, kOmega);
        std::string error;
        // S2-③ 之后非周期面由设备内核自己处理（越界 halo 记为不可用），所以挂载
        // 不再要求全周期域。
        if (!sim.enable_gpu(error))
            GTEST_SKIP() << error;
        EXPECT_TRUE(sim.uses_gpu());
        EXPECT_TRUE(error.empty()) << error;
    }

    TEST(MomentGpuParity, AcceptsSolidNodesWithoutLinks)
    {
        using Lattice = core::lattice::D3Q19;

        typename Engine<Lattice>::grid_t grid;
        grid.nx = 8;
        grid.ny = 8;
        grid.nz = 8;
        grid.periodic = {true, true, true};
        std::vector<std::uint8_t> solid(8 * 8 * 8, 0);
        solid[0] = 1;
        std::vector<core::SurfaceData> links;

        Engine<Lattice> sim(grid, solid, links, kOmega);
        std::string error;
        if (!sim.enable_gpu(error))
            GTEST_SKIP() << error;
        EXPECT_TRUE(sim.uses_gpu());
    }

    // ============================================================================
    //  S2：固体节点 + cut link 壁面
    // ============================================================================
    //
    //  带壁算例的验收与周期域一致：单步最大绝对误差 < 1e-13，多步相对 L2
    //  < 1e-10，设备内部逐位一致。壁面力的求和顺序在设备上是固定模式的树形
    //  归约，与 CPU 的顺序求和不同，所以力只比相对误差。

    namespace
    {

        /// 一个带球算例的几何：球心偏离域中心（避免净力被对称性消掉，否则力的相对
        /// 误差没有意义），半径 r 以内为固体。cut link 由固体点到流体方向的相邻对直接
        /// 给出（q 可指定），与 preprocessing 生成的是同一类数据，两侧共用同一张表，
        /// 因此对拍只比较实现差异。
        template <class Lattice>
        std::unique_ptr<Engine<Lattice>> make_walled_sphere(int n, double radius, double q,
                                                            int order, bool use_simd)
        {
            constexpr int dim = Lattice::D;
            const int nz = dim == 3 ? n : 1;

            typename Engine<Lattice>::grid_t grid;
            grid.nx = n;
            grid.ny = n;
            grid.nz = nz;
            grid.periodic = {true, true, dim == 3};

            const core::Index nodes = static_cast<core::Index>(n) * n * nz;
            std::vector<std::uint8_t> solid(nodes, 0);
            const double cx = 0.35 * (n - 1);
            const double cy = 0.45 * (n - 1);
            const double cz = 0.5 * (n - 1);
            for (int z = 0; z < nz; ++z)
                for (int y = 0; y < n; ++y)
                    for (int x = 0; x < n; ++x)
                    {
                        const double dx = x - cx;
                        const double dy = y - cy;
                        const double dz = dim == 3 ? z - cz : 0.0;
                        if (dx * dx + dy * dy + dz * dz <= radius * radius)
                            solid[static_cast<core::Index>(x) +
                                  static_cast<core::Index>(n) *
                                      (static_cast<core::Index>(y) +
                                       static_cast<core::Index>(n) * static_cast<core::Index>(z))] =
                                1;
                    }

            const auto index_of = [n, nz](int x, int y, int z)
            {
                return static_cast<core::Index>(x) +
                       static_cast<core::Index>(n) *
                           (static_cast<core::Index>(y) +
                            static_cast<core::Index>(n) * static_cast<core::Index>(z));
            };

            // 固体 -> 流体方向的相邻对，方向就是 iterate 时的格子方向。
            std::vector<core::SurfaceData> links;
            for (int z = 0; z < nz; ++z)
                for (int y = 0; y < n; ++y)
                    for (int x = 0; x < n; ++x)
                    {
                        const core::Index w = index_of(x, y, z);
                        if (!solid[w])
                            continue;
                        for (int i = 0; i < Lattice::Q; ++i)
                        {
                            const int fx = x + Lattice::c_at(i, 0);
                            const int fy = y + (dim >= 2 ? Lattice::c_at(i, 1) : 0);
                            const int fz = z + (dim >= 3 ? Lattice::c_at(i, 2) : 0);
                            if (fx < 0 || fx >= n || fy < 0 || fy >= n || fz < 0 || fz >= nz)
                                continue;
                            const core::Index f = index_of(fx, fy, fz);
                            if (solid[f])
                                continue;
                            core::SurfaceData link;
                            link.wall_idx = w;
                            link.fluid_idx = f;
                            link.direction = i;
                            link.q = q;
                            link.zone_id = 0;
                            links.push_back(link);
                        }
                    }

            auto sim = std::make_unique<Engine<Lattice>>(grid, solid, links, kOmega);
            sim->kernel().set_reconstruction_order(order);
            sim->kernel().set_use_simd(use_simd);

            sim->initialize(
                [n](int global_x, int global_y, int global_z, auto view, core::Index idx)
                {
                    const double x = 2.0 * kPi * (global_x + 0.5) / n;
                    const double y = 2.0 * kPi * (global_y + 0.5) / n;
                    const double z = 2.0 * kPi * (global_z + 0.5) / n;
                    view.set_rho(idx, 1.0);
                    view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y));
                    view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y));
                    if constexpr (Engine<Lattice>::dim == 3)
                        view.set_u(idx, 2, kU0 * std::sin(z) * std::cos(x) * kZAmplitudeScale);
                    for (int c = 0;
                         c <
                         opencal::representation::moment::MomentLayout<Engine<Lattice>::dim>::n_pi;
                         ++c)
                        view.set_pi(idx, c, 0.0);
                });
            return sim;
        }

        /// 壁面力与 CPU 的相对误差（设备侧是固定模式的树形归约，顺序与 CPU 不同）。
        template <class Lattice> Diff compare_force(Engine<Lattice> &lhs, Engine<Lattice> &rhs)
        {
            const auto &fa = lhs.force();
            const auto &fb = rhs.force();
            double max_abs = 0.0;
            double num = 0.0;
            double den = 0.0;
            const auto acc = [&](double va, double vb)
            {
                const double d = va - vb;
                max_abs = std::max(max_abs, std::fabs(d));
                num += d * d;
                den += vb * vb;
            };
            for (int d = 0; d < Lattice::D; ++d)
                acc(fa.total()[static_cast<std::size_t>(d)],
                    fb.total()[static_cast<std::size_t>(d)]);
            for (int k = 0; k < 3; ++k)
                acc(fa.moment()[static_cast<std::size_t>(k)],
                    fb.moment()[static_cast<std::size_t>(k)]);

            Diff out;
            out.max_abs = max_abs;
            out.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
            return out;
        }

        // ============================================================================
        //  多块设备后端：每块一个引擎、分解 halo 与设备侧交换
        // ============================================================================

        template <class Lattice> struct DecomposedFixture
        {
            std::unique_ptr<Engine<Lattice>> engine;
            std::vector<communication::MpiBlockInfo> infos;
        };

        template <class Lattice, class Init>
        DecomposedFixture<Lattice> make_decomposed_fixture(
            core::Index nx, core::Index ny, core::Index nz, std::array<int, 3> block_counts,
            std::array<bool, 3> periodic, int order, bool use_simd,
            const std::vector<std::uint8_t> *global_solid, Init init)
        {
            constexpr int dim = Lattice::D;
            opencal::GridSpec global;
            global.Nx = nx;
            global.Ny = ny;
            global.Nz = nz;
            global.per_x = periodic[0];
            global.per_y = periodic[1];
            global.per_z = periodic[2];

            domain::BlockDecompositionSpec dspec;
            dspec.blocks = block_counts;
            dspec.halo_radius = 1;
            dspec.per_x = periodic[0];
            dspec.per_y = periodic[1];
            dspec.per_z = periodic[2];
            auto forest = domain::DomainDecomposer::generate_uniform(nx, ny, nz, dspec);
            const std::size_t n_blocks = static_cast<std::size_t>(block_counts[0]) *
                                         static_cast<std::size_t>(block_counts[1]) *
                                         static_cast<std::size_t>(block_counts[2]);
            std::vector<std::vector<core::Index>> ranks(1);
            for (std::size_t local_block_index = 0; local_block_index < n_blocks;
                 ++local_block_index)
                ranks[0].push_back(static_cast<core::Index>(local_block_index));
            LatticeTag tag = LatticeTag::D3Q19;
            if constexpr (dim == 2)
                tag = LatticeTag::D2Q9;
            else if constexpr (Lattice::Q == 27)
                tag = LatticeTag::D3Q27;
            auto infos = communication::HaloTopologyBuilder::build(forest, ranks, tag);
            EXPECT_EQ(infos.size(), n_blocks);
            const domain::GridGeometry global_geometry(global);

            std::vector<std::unique_ptr<typename Engine<Lattice>::block_t>> blocks;
            blocks.reserve(n_blocks);
            for (std::size_t local_block_index = 0; local_block_index < n_blocks;
                 ++local_block_index)
            {
                const auto &block_domain = infos[local_block_index].block;
                const core::Index total = block_domain.total_nodes();
                const domain::GridGeometry local_geometry(block_domain.nx(), block_domain.ny(),
                                                          block_domain.nz());
                const domain::BlockGeometry block_geometry(block_domain, global_geometry);
                std::vector<std::uint8_t> local_solid(static_cast<std::size_t>(total), 0);
                for (core::Index n = 0; n < total; ++n)
                {
                    const core::LatticeIndex global_cell =
                        block_geometry.to_global(local_geometry.coords(n));
                    if (!global_geometry.box().contains(global_cell))
                    {
                        local_solid[static_cast<std::size_t>(n)] = 1;
                        continue;
                    }
                    if (global_solid != nullptr && !global_solid->empty())
                        local_solid[static_cast<std::size_t>(n)] =
                            (*global_solid)[static_cast<std::size_t>(
                                global_geometry.flat_index(global_cell))];
                }

                std::vector<std::uint8_t> owned(static_cast<std::size_t>(total), 0);
                for (core::Index n = 0; n < total; ++n)
                {
                    if (local_solid[static_cast<std::size_t>(n)] != 0)
                        continue;
                    const core::LatticeIndex memory_cell = local_geometry.coords(n);
                    const int lx = memory_cell.x;
                    const int ly = memory_cell.y;
                    const int lz = memory_cell.z;
                    if (lx < static_cast<int>(block_domain.inner_x_begin()) ||
                        lx >= static_cast<int>(block_domain.inner_x_end()) ||
                        ly < static_cast<int>(block_domain.inner_y_begin()) ||
                        ly >= static_cast<int>(block_domain.inner_y_end()) ||
                        lz < static_cast<int>(block_domain.inner_z_begin()) ||
                        lz >= static_cast<int>(block_domain.inner_z_end()))
                        continue;
                    const core::LatticeIndex global_cell = block_geometry.to_global(memory_cell);
                    const int global_x = global_cell.x;
                    const int global_y = global_cell.y;
                    const int global_z = global_cell.z;
                    if (global_x < 0 || global_x >= static_cast<int>(nx) || global_y < 0 ||
                        global_y >= static_cast<int>(ny) || global_z < 0 ||
                        global_z >= static_cast<int>(nz))
                        continue;
                    if (!periodic[0] && (global_x == 0 || global_x == static_cast<int>(nx) - 1))
                        continue;
                    if (!periodic[1] && (global_y == 0 || global_y == static_cast<int>(ny) - 1))
                        continue;
                    if constexpr (dim >= 3)
                    {
                        if (!periodic[2] && (global_z == 0 || global_z == static_cast<int>(nz) - 1))
                            continue;
                    }
                    owned[static_cast<std::size_t>(n)] = 1;
                }

                typename Engine<Lattice>::grid_t grid;
                grid.nx = static_cast<int>(block_domain.nx());
                grid.ny = static_cast<int>(block_domain.ny());
                grid.nz = static_cast<int>(block_domain.nz());
                grid.periodic = {block_domain.halo_x() > 0 ? false : periodic[0],
                                 block_domain.halo_y() > 0 ? false : periodic[1],
                                 dim == 3 ? (block_domain.halo_z() > 0 ? false : periodic[2])
                                          : false};
                const domain::GridGeometry global_grid(
                    static_cast<int>(nx), static_cast<int>(ny), static_cast<int>(dim == 3 ? nz : 1),
                    periodic[0], periodic[1], dim == 3 ? periodic[2] : false);
                grid.transform = domain::BlockGeometry(block_domain, global_grid).transform();
                auto block = std::make_unique<typename Engine<Lattice>::block_t>(
                    block_domain, grid, std::move(local_solid), std::vector<core::SurfaceData>{},
                    kOmega);
                block->kernel->set_reconstruction_order(order);
                block->kernel->set_use_simd(use_simd);
                block->kernel->set_owned_mask(std::move(owned));
                block->refresh_update_nodes();
                blocks.push_back(std::move(block));
            }

            std::vector<typename Engine<Lattice>::block_t *> ptrs;
            ptrs.reserve(blocks.size());
            for (auto &block : blocks)
                ptrs.push_back(block.get());
            using Halo = pipeline::moment::MomentMpiHalo<Lattice, core::real_t, core::real_t,
                                                         dynamics::relaxation::NoSgs>;
            auto halo = std::make_unique<Halo>();
            halo->init(ptrs, infos, std::make_unique<communication::IntraRankTransport>());

            auto engine = std::make_unique<Engine<Lattice>>(global, std::move(blocks),
                                                            std::move(halo), kOmega);
            engine->initialize(init);
            return {std::move(engine), std::move(infos)};
        }

        template <class Lattice>
        Diff compare_inner_states(Engine<Lattice> &lhs, Engine<Lattice> &rhs)
        {
            lhs.sync_to_host();
            rhs.sync_to_host();
            EXPECT_EQ(lhs.num_local_blocks(), rhs.num_local_blocks());

            double max_abs = 0.0;
            double num = 0.0;
            double den = 0.0;
            auto acc = [&](double va, double vb)
            {
                const double d = va - vb;
                max_abs = std::max(max_abs, std::fabs(d));
                num += d * d;
                den += vb * vb;
            };
            const std::size_t n_blocks = std::min(lhs.num_local_blocks(), rhs.num_local_blocks());
            for (std::size_t local_block_index = 0; local_block_index < n_blocks;
                 ++local_block_index)
            {
                const auto &block_domain =
                    lhs.block(static_cast<int>(local_block_index)).block_domain;
                EXPECT_EQ(block_domain.nx(),
                          rhs.block(static_cast<int>(local_block_index)).block_domain.nx());
                const domain::GridGeometry local_geometry(block_domain.nx(), block_domain.ny(),
                                                          block_domain.nz());
                auto a = lhs.block(static_cast<int>(local_block_index)).current_view();
                auto b = rhs.block(static_cast<int>(local_block_index)).current_view();
                for (core::Index iz = block_domain.inner_z_begin(); iz < block_domain.inner_z_end();
                     ++iz)
                    for (core::Index iy = block_domain.inner_y_begin();
                         iy < block_domain.inner_y_end(); ++iy)
                        for (core::Index ix = block_domain.inner_x_begin();
                             ix < block_domain.inner_x_end(); ++ix)
                        {
                            const core::Index n = local_geometry.flat_index(core::LatticeIndex{
                                static_cast<int>(ix), static_cast<int>(iy), static_cast<int>(iz)});
                            acc(a.rho(n), b.rho(n));
                            for (int d = 0; d < Lattice::D; ++d)
                                acc(a.u(n, d), b.u(n, d));
                            for (int c = 0;
                                 c <
                                 opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                                 ++c)
                                acc(a.pi(n, c), b.pi(n, c));
                        }
            }

            Diff out;
            out.max_abs = max_abs;
            out.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
            return out;
        }

        template <class Lattice>
        void copy_host_layers_multi(Engine<Lattice> &source, Engine<Lattice> &destination)
        {
            source.sync_to_host();
            ASSERT_TRUE(source.num_local_blocks() == destination.num_local_blocks());
            auto copy_storage = [](const auto &from, auto &to)
            {
                for (core::Index c = 0; c < from.num_components(); ++c)
                {
                    const auto *a = from.component(c);
                    auto *b = to.component(c);
                    std::copy(a, a + from.padded_nodes(), b);
                }
            };
            for (std::size_t local_block_index = 0; local_block_index < source.num_local_blocks();
                 ++local_block_index)
            {
                auto &s = *source.block(static_cast<int>(local_block_index)).storage;
                auto &d = *destination.block(static_cast<int>(local_block_index)).storage;
                for (int layer = 0; layer < 2; ++layer)
                {
                    copy_storage(s.state(layer).macro, d.state(layer).macro);
                    copy_storage(s.state(layer).pi, d.state(layer).pi);
                }
            }
        }

        template <class Lattice, class Init>
        std::unique_ptr<Engine<Lattice>> make_single_block_reference(core::Index nx, core::Index ny,
                                                                     core::Index nz,
                                                                     std::array<bool, 3> periodic,
                                                                     int order, bool use_simd,
                                                                     Init init)
        {
            typename Engine<Lattice>::grid_t grid;
            grid.nx = static_cast<int>(nx);
            grid.ny = static_cast<int>(ny);
            grid.nz = static_cast<int>(nz);
            grid.periodic = periodic;
            const core::Index nodes = nx * ny * nz;
            std::vector<std::uint8_t> solid(static_cast<std::size_t>(nodes), 0);
            std::vector<core::SurfaceData> links;
            auto sim = std::make_unique<Engine<Lattice>>(grid, solid, links, kOmega);
            sim->kernel().set_reconstruction_order(order);
            sim->kernel().set_use_simd(use_simd);
            sim->initialize(init);
            return sim;
        }

        /// 逐块内区按全局坐标映射到单块参考，比较全部 rho/u/Pi 的位模式。
        template <class Lattice>
        std::size_t count_inner_mismatches_bitwise(Engine<Lattice> &multi,
                                                   Engine<Lattice> &reference, core::Index nx,
                                                   core::Index ny, core::Index nz)
        {
            multi.sync_to_host();
            reference.sync_to_host();
            const domain::GridGeometry global_geometry(nx, ny, nz, /*per_x=*/true, /*per_y=*/true,
                                                       Lattice::D == 3);
            auto ref_view = reference.current_view();
            std::size_t mismatches = 0;
            for (std::size_t block_index = 0; block_index < multi.num_local_blocks(); ++block_index)
            {
                const auto &block_domain = multi.block(static_cast<int>(block_index)).block_domain;
                const domain::GridGeometry local_geometry(block_domain.nx(), block_domain.ny(),
                                                          block_domain.nz());
                const domain::BlockGeometry block_geometry(block_domain, global_geometry);
                auto view = multi.block(static_cast<int>(block_index)).current_view();
                for (core::Index iz = block_domain.inner_z_begin(); iz < block_domain.inner_z_end();
                     ++iz)
                    for (core::Index iy = block_domain.inner_y_begin();
                         iy < block_domain.inner_y_end(); ++iy)
                        for (core::Index ix = block_domain.inner_x_begin();
                             ix < block_domain.inner_x_end(); ++ix)
                        {
                            const core::Index n = local_geometry.flat_index(core::LatticeIndex{
                                static_cast<int>(ix), static_cast<int>(iy), static_cast<int>(iz)});
                            const core::LatticeIndex global_cell =
                                block_geometry.to_global(local_geometry.coords(n));
                            if (global_cell.x < 0 || global_cell.x >= static_cast<int>(nx) ||
                                global_cell.y < 0 || global_cell.y >= static_cast<int>(ny) ||
                                (Lattice::D == 3 &&
                                 (global_cell.z < 0 || global_cell.z >= static_cast<int>(nz))))
                                continue;
                            const core::Index ref_index =
                                static_cast<core::Index>(global_cell.x) +
                                nx *
                                    (static_cast<core::Index>(global_cell.y) +
                                     ny * (Lattice::D == 3 ? static_cast<core::Index>(global_cell.z)
                                                           : core::Index{0}));
                            mismatches += view.rho(n) != ref_view.rho(ref_index);
                            for (int d = 0; d < Lattice::D; ++d)
                                mismatches += view.u(n, d) != ref_view.u(ref_index, d);
                            for (int c = 0;
                                 c <
                                 opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                                 ++c)
                                mismatches += view.pi(n, c) != ref_view.pi(ref_index, c);
                        }
            }
            return mismatches;
        }

    } // namespace

    TEST(MomentGpuParity, DecomposedSingleBlockWithHaloMatchesCpu)
    {
        using Lattice = core::lattice::D3Q19;
        const core::Index nx = 8, ny = 4, nz = 4;
        auto init =
            [nx, ny, nz](int global_x, int global_y, int global_z, auto view, core::Index idx)
        {
            const double x = 2.0 * kPi * (global_x + 0.5) / nx;
            const double y = 2.0 * kPi * (global_y + 0.5) / ny;
            const double z = 2.0 * kPi * (global_z + 0.5) / nz;
            view.set_rho(idx, 1.0);
            view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y) * std::cos(z));
            view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y) * std::cos(z));
            view.set_u(idx, 2, kU0 * std::sin(z) * std::cos(x) * 0.5);
            for (int c = 0; c < opencal::representation::moment::MomentLayout<3>::n_pi; ++c)
                view.set_pi(idx, c, 0.0);
        };

        auto cpu = make_decomposed_fixture<Lattice>(nx, ny, nz, {2, 1, 1}, {true, true, true}, 3,
                                                    false, nullptr, init);
        auto gpu = make_decomposed_fixture<Lattice>(nx, ny, nz, {2, 1, 1}, {true, true, true}, 3,
                                                    true, nullptr, init);
        ASSERT_TRUE(gpu.engine->num_local_blocks() == 2u);
        ASSERT_TRUE(gpu.infos[0].block.halo_x() > 0);

        std::string error;
        if (!gpu.engine->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*cpu.engine, 5);
        run(*gpu.engine, 5);

        const Diff diff = compare_inner_states(*cpu.engine, *gpu.engine);
        std::printf("[parity] 多块 2x1x1（每 rank 1 块带分解 halo）5 步：max|Δ| = %.3e\n",
                    diff.max_abs);
        EXPECT_LT(diff.max_abs, 1e-12) << "多块 halo 最大绝对误差 " << diff.max_abs;
    }

    namespace
    {
        constexpr core::Index kMixedNx = 9;
        constexpr core::Index kMixedNy = 4;
        constexpr core::Index kMixedNz = 4;

        template <class Lattice, class Init>
        auto make_mixed_size_pair(core::Index nx, core::Index ny, core::Index nz, bool use_simd,
                                  Init init)
        {
            auto reference = make_single_block_reference<Lattice>(nx, ny, nz, {true, true, true}, 3,
                                                                  use_simd, init);
            auto mixed = make_decomposed_fixture<Lattice>(nx, ny, nz, {2, 1, 1}, {true, true, true},
                                                          3, use_simd, nullptr, init);
            EXPECT_EQ(mixed.engine->num_local_blocks(), 2u);
            if (mixed.engine->num_local_blocks() == 2u)
                EXPECT_NE(mixed.engine->block(0).block_domain.nx(),
                          mixed.engine->block(1).block_domain.nx());
            return std::make_pair(std::move(reference), std::move(mixed));
        }

        template <class Lattice> auto make_mixed_size_tgv_pair(bool use_simd)
        {
            constexpr core::Index nx = kMixedNx;
            constexpr core::Index ny = kMixedNy;
            constexpr core::Index nz = kMixedNz;
            auto init = [](int global_x, int global_y, int global_z, auto view, core::Index idx)
            {
                const double x = 2.0 * kPi * (global_x + 0.5) / nx;
                const double y = 2.0 * kPi * (global_y + 0.5) / ny;
                const double z = 2.0 * kPi * (global_z + 0.5) / nz;
                view.set_rho(idx, 1.0 + 0.02 * std::sin(x) * std::cos(y));
                view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y) * std::cos(z));
                view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y) * std::cos(z));
                view.set_u(idx, 2, kU0 * std::sin(z) * std::cos(x) * 0.5);
                for (int c = 0; c < opencal::representation::moment::MomentLayout<3>::n_pi; ++c)
                    view.set_pi(idx, c, 0.0);
            };
            return make_mixed_size_pair<Lattice>(nx, ny, nz, use_simd, init);
        }
    } // namespace

    TEST(MomentGpuParity, MixedSizeBlocksOnSameRankMatchSingleBlockCpu)
    {
        using Lattice = core::lattice::D3Q19;
        auto pair = make_mixed_size_tgv_pair<Lattice>(/*use_simd=*/false);
        auto &reference = *pair.first;
        auto &mixed = *pair.second.engine;
        run(reference, 5);
        run(mixed, 5);
        EXPECT_EQ(count_inner_mismatches_bitwise(mixed, reference, kMixedNx, kMixedNy, kMixedNz),
                  0u)
            << "CPU 混合尺寸块与单块串行参考出现逐位差异";
    }

    TEST(MomentGpuParity, MixedSizeBlocksOnSameRankMatchSingleBlockGpu)
    {
        using Lattice = core::lattice::D3Q19;
        auto pair = make_mixed_size_tgv_pair<Lattice>(/*use_simd=*/true);
        auto &reference = *pair.first;
        auto &mixed = *pair.second.engine;
        std::string error;
        if (!reference.enable_gpu(error))
            GTEST_SKIP() << error;
        if (!mixed.enable_gpu(error))
            GTEST_SKIP() << error;
        run(reference, 5);
        run(mixed, 5);
        EXPECT_EQ(count_inner_mismatches_bitwise(mixed, reference, kMixedNx, kMixedNy, kMixedNz),
                  0u)
            << "GPU 混合尺寸块与单块参考出现逐位差异";
    }

    TEST(MomentGpuParity, DecomposedEightBlocksD3Q27MatchesCpu)
    {
        using Lattice = core::lattice::D3Q27;
        const core::Index n = 8;
        auto init = [n](int global_x, int global_y, int global_z, auto view, core::Index idx)
        {
            const double x = 2.0 * kPi * (global_x + 0.5) / n;
            const double y = 2.0 * kPi * (global_y + 0.5) / n;
            const double z = 2.0 * kPi * (global_z + 0.5) / n;
            view.set_rho(idx, 1.0 + 0.01 * std::sin(x) * std::cos(y));
            view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y) * std::cos(z));
            view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y) * std::cos(z));
            view.set_u(idx, 2, kU0 * std::sin(z) * std::cos(x) * 0.5);
            for (int c = 0; c < opencal::representation::moment::MomentLayout<3>::n_pi; ++c)
                view.set_pi(idx, c, 0.0);
        };

        auto cpu = make_decomposed_fixture<Lattice>(n, n, n, {2, 2, 2}, {true, true, true}, 3,
                                                    false, nullptr, init);
        auto gpu = make_decomposed_fixture<Lattice>(n, n, n, {2, 2, 2}, {true, true, true}, 3, true,
                                                    nullptr, init);
        ASSERT_TRUE(gpu.engine->num_local_blocks() == 8u);

        std::string error;
        if (!gpu.engine->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*cpu.engine, 4);
        run(*gpu.engine, 4);

        const Diff diff = compare_inner_states(*cpu.engine, *gpu.engine);
        std::printf("[parity] 多块 2x2x2 D3Q27 order3 4 步：max|Δ| = %.3e\n", diff.max_abs);
        EXPECT_LT(diff.max_abs, 1e-12) << "八块 D3Q27 最大绝对误差 " << diff.max_abs;
    }

    TEST(MomentGpuParity, DecomposedTwoDimensionalMatchesCpu)
    {
        using Lattice = core::lattice::D2Q9;
        const core::Index nx = 16, ny = 8, nz = 1;
        auto init = [nx, ny](int global_x, int global_y, int, auto view, core::Index idx)
        {
            const double x = 2.0 * kPi * (global_x + 0.5) / nx;
            const double y = 2.0 * kPi * (global_y + 0.5) / ny;
            view.set_rho(idx, 1.0);
            view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y));
            view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y));
            for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c)
                view.set_pi(idx, c, 0.0);
        };

        auto cpu = make_decomposed_fixture<Lattice>(nx, ny, nz, {2, 2, 1}, {true, true, false}, 3,
                                                    false, nullptr, init);
        auto gpu = make_decomposed_fixture<Lattice>(nx, ny, nz, {2, 2, 1}, {true, true, false}, 3,
                                                    true, nullptr, init);
        ASSERT_TRUE(gpu.engine->num_local_blocks() == 4u);

        std::string error;
        if (!gpu.engine->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*cpu.engine, 4);
        run(*gpu.engine, 4);

        const Diff diff = compare_inner_states(*cpu.engine, *gpu.engine);
        std::printf("[parity] 多块 2x2x1 2D 4 步：max|Δ| = %.3e\n", diff.max_abs);
        EXPECT_LT(diff.max_abs, 1e-12) << "多块 2D 最大绝对误差 " << diff.max_abs;
    }

    TEST(MomentGpuParity, DecomposedDeviceRunsAreBitwiseIdentical)
    {
        using Lattice = core::lattice::D3Q19;
        const core::Index nx = 8, ny = 4, nz = 4;
        auto init =
            [nx, ny, nz](int global_x, int global_y, int global_z, auto view, core::Index idx)
        {
            const double x = 2.0 * kPi * (global_x + 0.5) / nx;
            const double y = 2.0 * kPi * (global_y + 0.5) / ny;
            const double z = 2.0 * kPi * (global_z + 0.5) / nz;
            view.set_rho(idx, 1.0);
            view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y) * std::cos(z));
            view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y) * std::cos(z));
            view.set_u(idx, 2, kU0 * std::sin(z) * std::cos(x) * 0.5);
            for (int c = 0; c < opencal::representation::moment::MomentLayout<3>::n_pi; ++c)
                view.set_pi(idx, c, 0.0);
        };
        auto first = make_decomposed_fixture<Lattice>(nx, ny, nz, {2, 1, 1}, {true, true, true}, 3,
                                                      true, nullptr, init);
        auto second = make_decomposed_fixture<Lattice>(nx, ny, nz, {2, 1, 1}, {true, true, true}, 3,
                                                       true, nullptr, init);
        std::string error;
        if (!first.engine->enable_gpu(error))
            GTEST_SKIP() << error;
        if (!second.engine->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*first.engine, 4);
        run(*second.engine, 4);

        const Diff diff = compare_inner_states(*first.engine, *second.engine);
        EXPECT_EQ(diff.max_abs, 0.0);
    }

    TEST(MomentGpuParity, DecomposedRestoreMatchesUninterruptedRun)
    {
        using Lattice = core::lattice::D3Q19;
        const core::Index nx = 8, ny = 4, nz = 4;
        auto init =
            [nx, ny, nz](int global_x, int global_y, int global_z, auto view, core::Index idx)
        {
            const double x = 2.0 * kPi * (global_x + 0.5) / nx;
            const double y = 2.0 * kPi * (global_y + 0.5) / ny;
            const double z = 2.0 * kPi * (global_z + 0.5) / nz;
            view.set_rho(idx, 1.0);
            view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y) * std::cos(z));
            view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y) * std::cos(z));
            view.set_u(idx, 2, kU0 * std::sin(z) * std::cos(x) * 0.5);
            for (int c = 0; c < opencal::representation::moment::MomentLayout<3>::n_pi; ++c)
                view.set_pi(idx, c, 0.0);
        };
        auto reference = make_decomposed_fixture<Lattice>(nx, ny, nz, {2, 1, 1}, {true, true, true},
                                                          3, true, nullptr, init);
        auto restored = make_decomposed_fixture<Lattice>(nx, ny, nz, {2, 1, 1}, {true, true, true},
                                                         3, true, nullptr, init);
        std::string error;
        if (!reference.engine->enable_gpu(error))
            GTEST_SKIP() << error;
        if (!restored.engine->enable_gpu(error))
            GTEST_SKIP() << error;

        constexpr int restore_step = 5;
        constexpr int total_steps = 11;
        run(*reference.engine, restore_step);
        copy_host_layers_multi(*reference.engine, *restored.engine);
        restored.engine->set_current_parity(restore_step & 1);
        restored.engine->mark_host_dirty();

        run(*reference.engine, total_steps - restore_step);
        run(*restored.engine, total_steps - restore_step);

        const Diff diff = compare_inner_states(*reference.engine, *restored.engine);
        EXPECT_EQ(diff.max_abs, 0.0) << "多块恢复与连续运行的最大差 " << diff.max_abs;
    }

    TEST(MomentGpuParity, DecomposedOpenChannelMatchesCpuWithPatches)
    {
        using Lattice = core::lattice::D3Q19;
        const core::Index nx = 8, ny = 4, nz = 4;
        auto init = [ny](int global_x, int global_y, int, auto view, core::Index idx)
        {
            const double phase = 2.0 * kPi * (global_y + 0.5) / ny;
            view.set_rho(idx, 1.0);
            view.set_u(idx, 0, kU0 + kSinusoidSlope * std::sin(phase) * (global_x + 1));
            view.set_u(idx, 1, 0.002 * std::cos(phase));
            view.set_u(idx, 2, 0.0);
            for (int c = 0; c < opencal::representation::moment::MomentLayout<3>::n_pi; ++c)
                view.set_pi(idx, c, 0.0);
        };

        auto cpu = make_decomposed_fixture<Lattice>(nx, ny, nz, {2, 1, 1}, {false, true, true}, 3,
                                                    false, nullptr, init);
        auto gpu = make_decomposed_fixture<Lattice>(nx, ny, nz, {2, 1, 1}, {false, true, true}, 3,
                                                    true, nullptr, init);
        ASSERT_TRUE(gpu.engine->num_local_blocks() == 2u);

        std::string error;
        if (!gpu.engine->enable_gpu(error))
            GTEST_SKIP() << error;

        std::vector<domain::BlockDomain> domains;
        for (const auto &info : gpu.infos)
            domains.push_back(info.block);
        const domain::GridGeometry grid(nx, ny, nz, false, true, true);
        const auto topology = domain::DecompositionTopology::build(domains, domains, {}, grid);
        const auto traits = boundaries::moment::make_builtin_moment_boundary_traits();

        boundaries::moment::BoundarySpec inlet;
        inlet.name = "VelocityInlet";
        inlet.velocity = {0.1, 0.0, 0.0};
        inlet.rho = 1.0;
        inlet.axis = 0;
        inlet.wall_dir = 1;
        inlet.zone_id = 0;
        boundaries::moment::BoundarySpec outlet;
        outlet.name = "ZeroGradientOutlet";
        outlet.axis = 0;
        outlet.wall_dir = -1;
        outlet.zone_id = 1;
        auto index_of = [nx, ny](int x, int y, int z)
        {
            return static_cast<core::Index>(x) +
                   nx * (static_cast<core::Index>(y) + ny * static_cast<core::Index>(z));
        };
        for (int z = 0; z < static_cast<int>(nz); ++z)
            for (int y = 0; y < static_cast<int>(ny); ++y)
            {
                inlet.patch.push_back({index_of(0, y, z), 0, false});
                const core::Index n = index_of(static_cast<int>(nx) - 1, y, z);
                outlet.patch.push_back({n, n - 1, true});
            }

        auto project = [&](Engine<Lattice> &engine, BoundaryKind kind,
                           const boundaries::moment::BoundarySpec &spec)
        {
            std::vector<const std::vector<std::uint8_t> *> solids;
            for (std::size_t local_block_index = 0; local_block_index < engine.num_local_blocks();
                 ++local_block_index)
                solids.push_back(&engine.block(static_cast<int>(local_block_index)).solid);
            const pipeline::moment::MomentBlockProjector projector(topology, solids, traits);
            auto projected = projector.project_boundary_spec({spec.name, spec.name, kind, &spec});
            EXPECT_TRUE(projected.error.empty()) << projected.error;
            return projected.specs;
        };
        const auto inlet_specs = project(*cpu.engine, BoundaryKind::VelocityInlet, inlet);
        const auto outlet_specs = project(*cpu.engine, BoundaryKind::ZeroGradientOutlet, outlet);
        ASSERT_TRUE(inlet_specs.size() == 2u);
        ASSERT_TRUE(outlet_specs.size() == 2u);
        EXPECT_TRUE(!inlet_specs[0].patch.empty());
        EXPECT_TRUE(inlet_specs[1].patch.empty());
        EXPECT_TRUE(outlet_specs[0].patch.empty());
        EXPECT_TRUE(!outlet_specs[1].patch.empty());

        pipeline::PerformanceRegistry perf_cpu;
        pipeline::PerformanceRegistry perf_gpu;
        auto cpu_scheme =
            std::make_unique<scheme::MomentScheme<Lattice>>(std::move(cpu.engine), perf_cpu);
        auto gpu_scheme =
            std::make_unique<scheme::MomentScheme<Lattice>>(std::move(gpu.engine), perf_gpu);
        for (std::size_t local_block_index = 0; local_block_index < 2; ++local_block_index)
        {
            if (!inlet_specs[local_block_index].patch.empty())
            {
                cpu_scheme->add_boundary(static_cast<int>(local_block_index),
                                         BoundaryKind::VelocityInlet,
                                         inlet_specs[local_block_index]);
                gpu_scheme->add_boundary(static_cast<int>(local_block_index),
                                         BoundaryKind::VelocityInlet,
                                         inlet_specs[local_block_index]);
            }
            if (!outlet_specs[local_block_index].patch.empty())
            {
                cpu_scheme->add_boundary(static_cast<int>(local_block_index),
                                         BoundaryKind::ZeroGradientOutlet,
                                         outlet_specs[local_block_index]);
                gpu_scheme->add_boundary(static_cast<int>(local_block_index),
                                         BoundaryKind::ZeroGradientOutlet,
                                         outlet_specs[local_block_index]);
            }
        }

        pipeline::Driver driver_cpu;
        pipeline::Driver driver_gpu;
        for (int step = 0; step < 4; ++step)
        {
            driver_cpu.execute_step(*cpu_scheme);
            driver_gpu.execute_step(*gpu_scheme);
        }

        const Diff diff = compare_inner_states(cpu_scheme->engine(), gpu_scheme->engine());
        std::printf("[parity] 多块 2x1x1 入口/零梯度出口补丁 4 步：max|Δ| = %.3e\n", diff.max_abs);
        EXPECT_LT(diff.max_abs, 1e-12);
    }

    TEST(MomentGpuParity, SolidWallMatchesCpuSingleStep)
    {
        using Lattice = core::lattice::D3Q19;

        auto cpu = make_walled_sphere<Lattice>(16, 4.5, 0.5, 3, /*use_simd=*/false);
        auto gpu = make_walled_sphere<Lattice>(16, 4.5, 0.5, 3, /*use_simd=*/true);

        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        // 先跑几步让 Pi 与壁面力都长起来，再比一步。
        run(*cpu, 3);
        run(*gpu, 3);

        step(*cpu);
        step(*gpu);

        const Diff state = compare_states(*cpu, *gpu);
        const Diff force = compare_force(*cpu, *gpu);
        std::printf("[parity] 球壁单步：max|Δ| = %.3e，力 rel L2 = %.3e\n", state.max_abs,
                    force.rel_l2);
        EXPECT_LT(state.max_abs, 1e-13) << "带壁单步最大绝对误差 " << state.max_abs;
        EXPECT_LT(force.rel_l2, 1e-10) << "壁面力相对误差 " << force.rel_l2;
    }

    TEST(MomentGpuParity, SolidWallMatchesCpuManySteps)
    {
        using Lattice = core::lattice::D3Q19;

        auto cpu = make_walled_sphere<Lattice>(24, 6.0, 0.5, 3, /*use_simd=*/false);
        auto gpu = make_walled_sphere<Lattice>(24, 6.0, 0.5, 3, /*use_simd=*/true);

        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*cpu, 60);
        run(*gpu, 60);

        const Diff state = compare_states(*cpu, *gpu);
        const Diff force = compare_force(*cpu, *gpu);
        std::printf("[parity] 球壁 60 步：rel L2 = %.3e，力 rel L2 = %.3e\n", state.rel_l2,
                    force.rel_l2);
        EXPECT_LT(state.rel_l2, 1e-10) << "带壁 60 步相对 L2 " << state.rel_l2;
        EXPECT_LT(force.rel_l2, 1e-10) << "壁面力相对误差 " << force.rel_l2;
    }

    TEST(MomentGpuParity, InterpolatedWallMatchesCpu)
    {
        using Lattice = core::lattice::D3Q19;

        // q < 1/2 走“壁外一层线性混合”的分支：单步就对齐，避免误差淹没在长时间
        // 演化里。
        auto cpu = make_walled_sphere<Lattice>(16, 4.5, 0.3, 3, /*use_simd=*/false);
        auto gpu = make_walled_sphere<Lattice>(16, 4.5, 0.3, 3, /*use_simd=*/true);

        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*cpu, 5);
        run(*gpu, 5);

        const Diff state = compare_states(*cpu, *gpu);
        const Diff force = compare_force(*cpu, *gpu);
        std::printf("[parity] 插值壁（q=0.3）：max|Δ| = %.3e，力 rel L2 = %.3e\n", state.max_abs,
                    force.rel_l2);
        EXPECT_LT(state.max_abs, 1e-13) << "插值壁最大绝对误差 " << state.max_abs;
        EXPECT_LT(force.rel_l2, 1e-10) << "壁面力相对误差 " << force.rel_l2;
    }

    TEST(MomentGpuParity, TwoDimensionalWallMatchesCpu)
    {
        using Lattice = core::lattice::D2Q9;

        auto cpu = make_walled_sphere<Lattice>(48, 12.0, 0.5, 3, /*use_simd=*/false);
        auto gpu = make_walled_sphere<Lattice>(48, 12.0, 0.5, 3, /*use_simd=*/true);

        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*cpu, 20);
        run(*gpu, 20);

        const Diff state = compare_states(*cpu, *gpu);
        const Diff force = compare_force(*cpu, *gpu);
        std::printf("[parity] 2D 圆柱 20 步：max|Δ| = %.3e，力 rel L2 = %.3e\n", state.max_abs,
                    force.rel_l2);
        EXPECT_LT(state.max_abs, 1e-13) << "2D 带壁最大绝对误差 " << state.max_abs;
        EXPECT_LT(force.rel_l2, 1e-10) << "壁面力相对误差 " << force.rel_l2;
    }

    TEST(MomentGpuParity, WalledRunsAreBitwiseIdentical)
    {
        using Lattice = core::lattice::D3Q19;

        auto first = make_walled_sphere<Lattice>(16, 4.5, 0.5, 3, /*use_simd=*/true);
        auto second = make_walled_sphere<Lattice>(16, 4.5, 0.5, 3, /*use_simd=*/true);

        std::string error;
        if (!first->enable_gpu(error))
            GTEST_SKIP() << error;
        if (!second->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*first, 15);
        run(*second, 15);

        first->sync_to_host();
        second->sync_to_host();

        auto a = first->current_view();
        auto b = second->current_view();
        for (core::Index i = 0; i < a.num_nodes(); ++i)
        {
            ASSERT_TRUE(a.rho(i) == b.rho(i));
            for (int d = 0; d < Lattice::D; ++d)
                ASSERT_TRUE(a.u(i, d) == b.u(i, d));
            for (int c = 0; c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                 ++c)
                ASSERT_TRUE(a.pi(i, c) == b.pi(i, c));
        }

        // 壁面力也必须是逐位可重复的：归约是固定模式的树形求和，不看线程调度。
        const auto &fa = first->force();
        const auto &fb = second->force();
        for (int d = 0; d < Lattice::D; ++d)
            ASSERT_TRUE(fa.total()[static_cast<std::size_t>(d)] ==
                        fb.total()[static_cast<std::size_t>(d)]);
        for (int k = 0; k < 3; ++k)
            ASSERT_TRUE(fa.moment()[static_cast<std::size_t>(k)] ==
                        fb.moment()[static_cast<std::size_t>(k)]);
    }

    TEST(MomentGpuParity, CumulantMatchesCpu)
    {
        using Lattice = core::lattice::D3Q19;
        using Sgs = opencal::dynamics::relaxation::NoSgs;

        auto cpu = make_cpu_reference<Lattice>(16, 3);
        auto gpu = make_tgv<Lattice>(16, 3, /*use_simd=*/true);

        std::vector<std::uint8_t> solid(16 * 16 * 16, 0);
        cpu->kernel().set_collision(
            dynamics::make_moment_collision<Lattice, core::real_t, core::real_t, Sgs, false>(
                "Cumulant", kOmega, Sgs{},
                core::span<const std::uint8_t>(solid.data(), solid.size())),
            "Cumulant");
        gpu->kernel().set_collision(
            dynamics::make_moment_collision<Lattice, core::real_t, core::real_t, Sgs, false>(
                "Cumulant", kOmega, Sgs{},
                core::span<const std::uint8_t>(solid.data(), solid.size())),
            "Cumulant");

        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        run(*cpu, 10);
        run(*gpu, 10);

        const Diff diff = compare_states(*cpu, *gpu);
        std::printf("[parity] Cumulant/order3 10 步：max|Δ| = %.3e\n", diff.max_abs);
        EXPECT_LT(diff.max_abs, 1e-12) << "Cumulant 最大绝对误差 " << diff.max_abs;
    }

    // ============================================================================
    //  S2-③：非周期面（入口 / 零梯度出口 / 对流出口）
    // ============================================================================
    //
    //  这里的对拍走完整的 MomentScheme：同一份 BoundarySpec 分别交给 CPU 方案
    //  （post_stream sweep）与设备方案（gather 末尾的补丁内核），因此同时验证补丁
    //  内核、scheme 的下发时机与壁面之后的先后顺序。

    namespace
    {

        /// scheme 持有 perf registry 的引用，测试里用函数静态对象给它一个长寿的宿主。
        pipeline::PerformanceRegistry &test_perf()
        {
            static pipeline::PerformanceRegistry registry;
            return registry;
        }

        /// Outlet condition on the x = nx-1 face of the channel.
        enum class OutletMode
        {
            ZeroGradient,
            Convective,
            Pressure
        };

        /// 一个沿 x 的通道：x=0 是速度入口，x=nx-1 是出口（零梯度、对流或定压），
        /// 其余周期。补丁节点与 preprocessing 的 patch_from_zone 同构：入口只有 node，
        /// 出口的 donor 向内部退一格。
        template <class Lattice>
        std::unique_ptr<scheme::MomentScheme<Lattice>> make_open_channel(
            int nx, int ny, int nz, OutletMode outlet_mode, core::real_t coefficient, int order,
            bool use_simd, bool enable_device, std::string &error)
        {
            constexpr int dim = Lattice::D;
            using engine_t = Engine<Lattice>;

            typename engine_t::grid_t grid;
            grid.nx = nx;
            grid.ny = ny;
            grid.nz = nz;
            grid.periodic = {false, true, dim == 3};

            const core::Index nodes = static_cast<core::Index>(nx) * ny * nz;
            std::vector<std::uint8_t> solid(nodes, 0);
            std::vector<core::SurfaceData> links;

            auto sim = std::make_unique<engine_t>(grid, solid, links, kOmega);
            sim->kernel().set_reconstruction_order(order);
            sim->kernel().set_use_simd(use_simd);

            // 均匀流叠加一个小的横向扰动：纯均匀态下三种条件都会退化，扰动让 Pi 与
            // 对流混合真的参与对拍。
            sim->initialize(
                [ny, nz](int, int global_y, int global_z, auto view, core::Index idx)
                {
                    const double y = 2.0 * kPi * (global_y + 0.5) / ny;
                    const double z = dim == 3 ? 2.0 * kPi * (global_z + 0.5) / nz : 0.0;
                    view.set_rho(idx, 1.0);
                    view.set_u(idx, 0,
                               kU0 * (1.0 + kModulationDepth * std::sin(y) *
                                                (dim == 3 ? std::cos(z) : 1.0)));
                    view.set_u(idx, 1, kU0 * kCrossSlope * std::sin(y));
                    if constexpr (dim == 3)
                        view.set_u(idx, 2, kU0 * kCrossSlope * std::sin(z));
                    for (int c = 0; c < opencal::representation::moment::MomentLayout<dim>::n_pi;
                         ++c)
                        view.set_pi(idx, c, 0.0);
                });

            if (enable_device && !sim->enable_gpu(error))
                return nullptr;

            auto scheme =
                std::make_unique<scheme::MomentScheme<Lattice>>(std::move(sim), test_perf());

            boundaries::moment::BoundarySpec inlet;
            inlet.name = "VelocityInlet";
            inlet.velocity = {kU0, 0, 0};
            inlet.rho = 1.0;
            inlet.axis = 0;
            inlet.wall_dir = 1;
            inlet.zone_id = 0;

            boundaries::moment::BoundarySpec outlet;
            switch (outlet_mode)
            {
            case OutletMode::ZeroGradient:
                outlet.name = "ZeroGradientOutlet";
                break;
            case OutletMode::Convective:
                outlet.name = "ConvectiveOutlet";
                outlet.coefficient = coefficient;
                break;
            case OutletMode::Pressure:
                outlet.name = "PressureOutlet";
                // A target away from the inlet density keeps the pinned value visible
                // in the state comparison instead of matching by coincidence.
                outlet.rho = 1.05;
                break;
            }
            outlet.axis = 0;
            outlet.wall_dir = -1;
            outlet.zone_id = 1;

            const core::Index nxu = static_cast<core::Index>(nx);
            const core::Index nyu = static_cast<core::Index>(ny);
            for (int z = 0; z < nz; ++z)
                for (int y = 0; y < ny; ++y)
                {
                    const core::Index row =
                        static_cast<core::Index>(y) + nyu * static_cast<core::Index>(z);
                    inlet.patch.push_back({nxu * row, 0, false});
                    const core::Index n = (nxu - 1) + nxu * row;
                    outlet.patch.push_back({n, n - 1, true});
                }

            BoundaryKind outlet_kind = BoundaryKind::ZeroGradientOutlet;
            if (outlet_mode == OutletMode::Convective)
                outlet_kind = BoundaryKind::ConvectiveOutlet;
            else if (outlet_mode == OutletMode::Pressure)
                outlet_kind = BoundaryKind::PressureOutlet;
            scheme->add_boundary(BoundaryKind::VelocityInlet, inlet);
            scheme->add_boundary(outlet_kind, outlet);
            return scheme;
        }

        template <class Lattice> void run_scheme(scheme::MomentScheme<Lattice> &sim, int steps)
        {
            pipeline::Driver driver;
            for (int s = 0; s < steps; ++s)
                driver.execute_step(sim);
        }

    } // namespace

    TEST(MomentGpuParity, InletAndZeroGradientOutletMatchCpu)
    {
        using Lattice = core::lattice::D3Q19;

        std::string error;
        auto gpu = make_open_channel<Lattice>(16, 8, 8, OutletMode::ZeroGradient, 1.0, 3,
                                              /*use_simd=*/true,
                                              /*enable_device=*/true, error);
        if (!gpu)
            GTEST_SKIP() << error;
        auto cpu = make_open_channel<Lattice>(16, 8, 8, OutletMode::ZeroGradient, 1.0, 3,
                                              /*use_simd=*/false,
                                              /*enable_device=*/false, error);

        // 单步：先跑几步让 Pi 与面条件都进入状态，再比一步的绝对值。
        run_scheme(*cpu, 5);
        run_scheme(*gpu, 5);
        run_scheme(*cpu, 1);
        run_scheme(*gpu, 1);

        const Diff single = compare_states(cpu->engine(), gpu->engine());

        // 多步：40 步的累积误差用相对 L2 看。
        run_scheme(*cpu, 40);
        run_scheme(*gpu, 40);
        const Diff many = compare_states(cpu->engine(), gpu->engine());

        std::printf("[parity] 入口+零梯度单步：max|Δ| = %.3e；50 步 rel L2 = %.3e\n",
                    single.max_abs, many.rel_l2);
        EXPECT_LT(single.max_abs, 1e-13) << "非周期面单步最大绝对误差 " << single.max_abs;
        EXPECT_LT(many.rel_l2, 1e-10) << "非周期面 50 步相对 L2 " << many.rel_l2;
    }

    TEST(MomentGpuParity, ConvectiveOutletMatchesCpuTwoDimensional)
    {
        using Lattice = core::lattice::D2Q9;

        std::string error;
        auto gpu =
            make_open_channel<Lattice>(32, 16, 1, OutletMode::Convective, core::real_t(0.6), 3,
                                       /*use_simd=*/true,
                                       /*enable_device=*/true, error);
        if (!gpu)
            GTEST_SKIP() << error;
        auto cpu =
            make_open_channel<Lattice>(32, 16, 1, OutletMode::Convective, core::real_t(0.6), 3,
                                       /*use_simd=*/false,
                                       /*enable_device=*/false, error);

        run_scheme(*cpu, 5);
        run_scheme(*gpu, 5);
        run_scheme(*cpu, 1);
        run_scheme(*gpu, 1);
        const Diff single = compare_states(cpu->engine(), gpu->engine());

        run_scheme(*cpu, 25);
        run_scheme(*gpu, 25);
        const Diff many = compare_states(cpu->engine(), gpu->engine());

        std::printf("[parity] 2D 对流出口（c=0.6）：max|Δ| = %.3e；31 步 rel L2 = %.3e\n",
                    single.max_abs, many.rel_l2);
        EXPECT_LT(single.max_abs, 1e-13) << "对流出口单步最大绝对误差 " << single.max_abs;
        EXPECT_LT(many.rel_l2, 1e-10) << "对流出口 31 步相对 L2 " << many.rel_l2;
    }

    TEST(MomentGpuParity, PressureOutletMatchesCpu)
    {
        using Lattice = core::lattice::D3Q19;

        constexpr int nx = 16;
        constexpr int ny = 8;
        constexpr int nz = 8;

        std::string error;
        auto gpu =
            make_open_channel<Lattice>(nx, ny, nz, OutletMode::Pressure, 1.0, 3, /*use_simd=*/true,
                                       /*enable_device=*/true, error);
        if (!gpu)
            GTEST_SKIP() << error;
        auto cpu =
            make_open_channel<Lattice>(nx, ny, nz, OutletMode::Pressure, 1.0, 3, /*use_simd=*/false,
                                       /*enable_device=*/false, error);

        run_scheme(*cpu, 5);
        run_scheme(*gpu, 5);
        run_scheme(*cpu, 1);
        run_scheme(*gpu, 1);
        const Diff single = compare_states(cpu->engine(), gpu->engine());

        // The outlet face carries the target density on both paths; a match that
        // only copied the donor would leave it near the inlet density of 1.0.
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
            {
                const core::Index n =
                    static_cast<core::Index>(nx - 1) +
                    static_cast<core::Index>(nx) *
                        (static_cast<core::Index>(y) +
                         static_cast<core::Index>(ny) * static_cast<core::Index>(z));
                EXPECT_NEAR(cpu->engine().current_view().rho(n), 1.05, 1e-12);
                EXPECT_NEAR(gpu->engine().current_view().rho(n), 1.05, 1e-12);
            }

        run_scheme(*cpu, 25);
        run_scheme(*gpu, 25);
        const Diff many = compare_states(cpu->engine(), gpu->engine());

        std::printf("[parity] 定压出口：max|Δ| = %.3e；31 步 rel L2 = %.3e\n", single.max_abs,
                    many.rel_l2);
        EXPECT_LT(single.max_abs, 1e-13) << "定压出口单步最大绝对误差 " << single.max_abs;
        EXPECT_LT(many.rel_l2, 1e-10) << "定压出口 31 步相对 L2 " << many.rel_l2;
    }

    TEST(MomentGpuParity, PressureOutletMatchesCpuTwoDimensional)
    {
        using Lattice = core::lattice::D2Q9;

        constexpr int nx = 32;
        constexpr int ny = 16;

        std::string error;
        auto gpu =
            make_open_channel<Lattice>(nx, ny, 1, OutletMode::Pressure, 1.0, 3, /*use_simd=*/true,
                                       /*enable_device=*/true, error);
        if (!gpu)
            GTEST_SKIP() << error;
        auto cpu =
            make_open_channel<Lattice>(nx, ny, 1, OutletMode::Pressure, 1.0, 3, /*use_simd=*/false,
                                       /*enable_device=*/false, error);

        run_scheme(*cpu, 5);
        run_scheme(*gpu, 5);
        run_scheme(*cpu, 1);
        run_scheme(*gpu, 1);
        const Diff single = compare_states(cpu->engine(), gpu->engine());

        for (int y = 0; y < ny; ++y)
        {
            const core::Index n = static_cast<core::Index>(nx - 1) +
                                  static_cast<core::Index>(nx) * static_cast<core::Index>(y);
            EXPECT_NEAR(cpu->engine().current_view().rho(n), 1.05, 1e-12);
            EXPECT_NEAR(gpu->engine().current_view().rho(n), 1.05, 1e-12);
        }

        run_scheme(*cpu, 25);
        run_scheme(*gpu, 25);
        const Diff many = compare_states(cpu->engine(), gpu->engine());

        std::printf("[parity] 2D 定压出口：max|Δ| = %.3e；31 步 rel L2 = %.3e\n", single.max_abs,
                    many.rel_l2);
        EXPECT_LT(single.max_abs, 1e-13) << "2D 定压出口单步最大绝对误差 " << single.max_abs;
        EXPECT_LT(many.rel_l2, 1e-10) << "2D 定压出口 31 步相对 L2 " << many.rel_l2;
    }

    /// A channel bounded by solid walls on y = 0 and y = ny - 1.  Cut links are
    /// generated from every solid node to its fluid neighbours, the same shape the
    /// preprocessing stage emits, so one gather pass walks the wall links and the
    /// pressure outlet patch together.
    template <class Lattice>
    std::unique_ptr<scheme::MomentScheme<Lattice>> make_walled_channel(int nx, int ny, int nz,
                                                                       int order, bool use_simd,
                                                                       bool enable_device,
                                                                       std::string &error)
    {
        constexpr int dim = Lattice::D;
        using engine_t = Engine<Lattice>;

        typename engine_t::grid_t grid;
        grid.nx = nx;
        grid.ny = ny;
        grid.nz = nz;
        grid.periodic = {false, true, dim == 3};

        const core::Index nxu = static_cast<core::Index>(nx);
        const core::Index nyu = static_cast<core::Index>(ny);
        const core::Index nodes = nxu * nyu * static_cast<core::Index>(nz);
        const auto index_of = [nxu, nyu](int x, int y, int z)
        {
            return static_cast<core::Index>(x) +
                   nxu * (static_cast<core::Index>(y) + nyu * static_cast<core::Index>(z));
        };

        std::vector<std::uint8_t> solid(nodes, 0);
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x)
                    if (y == 0 || y == ny - 1)
                        solid[index_of(x, y, z)] = 1;

        std::vector<core::SurfaceData> links;
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x)
                {
                    const core::Index w = index_of(x, y, z);
                    if (!solid[w])
                        continue;
                    for (int i = 0; i < Lattice::Q; ++i)
                    {
                        const int fx = x + Lattice::c_at(i, 0);
                        const int fy = y + (dim >= 2 ? Lattice::c_at(i, 1) : 0);
                        const int fz = z + (dim >= 3 ? Lattice::c_at(i, 2) : 0);
                        if (fx < 0 || fx >= nx || fy < 0 || fy >= ny || fz < 0 || fz >= nz)
                            continue;
                        const core::Index f = index_of(fx, fy, fz);
                        if (solid[f])
                            continue;
                        core::SurfaceData link;
                        link.wall_idx = w;
                        link.fluid_idx = f;
                        link.direction = i;
                        link.q = 0.5;
                        link.zone_id = 0;
                        links.push_back(link);
                    }
                }

        auto sim = std::make_unique<engine_t>(grid, solid, links, kOmega);
        sim->kernel().set_reconstruction_order(order);
        sim->kernel().set_use_simd(use_simd);

        sim->initialize(
            [ny](int, int global_y, int, auto view, core::Index idx)
            {
                const double y = 2.0 * kPi * (global_y + 0.5) / ny;
                view.set_rho(idx, 1.0);
                view.set_u(idx, 0, kU0 * (1.0 + kModulationDepth * std::sin(y)));
                view.set_u(idx, 1, kU0 * kCrossSlope * std::sin(y));
                if constexpr (dim == 3)
                    view.set_u(idx, 2, 0.0);
                for (int c = 0; c < opencal::representation::moment::MomentLayout<dim>::n_pi; ++c)
                    view.set_pi(idx, c, 0.0);
            });

        if (enable_device && !sim->enable_gpu(error))
            return nullptr;

        auto scheme = std::make_unique<scheme::MomentScheme<Lattice>>(std::move(sim), test_perf());

        boundaries::moment::BoundarySpec inlet;
        inlet.name = "VelocityInlet";
        inlet.velocity = {kU0, 0, 0};
        inlet.rho = 1.0;
        inlet.axis = 0;
        inlet.wall_dir = 1;
        inlet.zone_id = 0;

        boundaries::moment::BoundarySpec outlet;
        outlet.name = "PressureOutlet";
        outlet.rho = 1.05;
        outlet.axis = 0;
        outlet.wall_dir = -1;
        outlet.zone_id = 1;

        // Only fluid rows carry face patches; the solid rows are closed by walls.
        for (int z = 0; z < nz; ++z)
            for (int y = 1; y < ny - 1; ++y)
            {
                inlet.patch.push_back({index_of(0, y, z), 0, false});
                const core::Index n = index_of(nx - 1, y, z);
                outlet.patch.push_back({n, n - 1, true});
            }

        scheme->add_boundary(BoundaryKind::VelocityInlet, inlet);
        scheme->add_boundary(BoundaryKind::PressureOutlet, outlet);
        return scheme;
    }

    TEST(MomentGpuParity, PressureOutletWithSolidLinksMatchesCpu)
    {
        using Lattice = core::lattice::D3Q19;

        constexpr int nx = 16;
        constexpr int ny = 10;
        constexpr int nz = 8;

        std::string error;
        auto gpu = make_walled_channel<Lattice>(nx, ny, nz, 3, /*use_simd=*/true,
                                                /*enable_device=*/true, error);
        if (!gpu)
            GTEST_SKIP() << error;
        auto cpu = make_walled_channel<Lattice>(nx, ny, nz, 3, /*use_simd=*/false,
                                                /*enable_device=*/false, error);

        run_scheme(*cpu, 5);
        run_scheme(*gpu, 5);
        run_scheme(*cpu, 1);
        run_scheme(*gpu, 1);
        const Diff single = compare_states(cpu->engine(), gpu->engine());

        for (int z = 0; z < nz; ++z)
            for (int y = 1; y < ny - 1; ++y)
            {
                const core::Index n =
                    static_cast<core::Index>(nx - 1) +
                    static_cast<core::Index>(nx) *
                        (static_cast<core::Index>(y) +
                         static_cast<core::Index>(ny) * static_cast<core::Index>(z));
                EXPECT_NEAR(cpu->engine().current_view().rho(n), 1.05, 1e-12);
                EXPECT_NEAR(gpu->engine().current_view().rho(n), 1.05, 1e-12);
            }

        run_scheme(*cpu, 25);
        run_scheme(*gpu, 25);
        const Diff many = compare_states(cpu->engine(), gpu->engine());

        std::printf("[parity] 带固壁 cut link 定压出口：max|Δ| = %.3e；31 步 rel L2 = %.3e\n",
                    single.max_abs, many.rel_l2);
        EXPECT_LT(single.max_abs, 1e-13) << "带壁定压出口单步最大绝对误差 " << single.max_abs;
        EXPECT_LT(many.rel_l2, 1e-10) << "带壁定压出口 31 步相对 L2 " << many.rel_l2;
    }

    TEST(MomentGpuParity, OpenFaceRunsAreBitwiseIdentical)
    {
        using Lattice = core::lattice::D3Q19;

        std::string error;
        auto first =
            make_open_channel<Lattice>(16, 8, 8, OutletMode::Convective, core::real_t(1.5), 3,
                                       /*use_simd=*/true,
                                       /*enable_device=*/true, error);
        if (!first)
            GTEST_SKIP() << error;
        auto second =
            make_open_channel<Lattice>(16, 8, 8, OutletMode::Convective, core::real_t(1.5), 3,
                                       /*use_simd=*/true,
                                       /*enable_device=*/true, error);
        if (!second)
            GTEST_SKIP() << error;

        run_scheme(*first, 15);
        run_scheme(*second, 15);

        first->engine().sync_to_host();
        second->engine().sync_to_host();

        auto a = first->engine().current_view();
        auto b = second->engine().current_view();
        for (core::Index i = 0; i < a.num_nodes(); ++i)
        {
            ASSERT_TRUE(a.rho(i) == b.rho(i));
            for (int d = 0; d < Lattice::D; ++d)
                ASSERT_TRUE(a.u(i, d) == b.u(i, d));
            for (int c = 0; c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                 ++c)
                ASSERT_TRUE(a.pi(i, c) == b.pi(i, c));
        }
    }

    // ============================================================================
    //  公开保存 API：编码前同步设备权威层
    // ============================================================================

    namespace
    {

        std::filesystem::path explicit_checkpoint_root(const char *tag)
        {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            auto dir = std::filesystem::temp_directory_path() /
                       ("opencal_moment_ckpt_" + std::string(tag) + "_" + std::to_string(stamp));
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
            return dir;
        }

        std::string explicit_checkpoint_yaml(bool restart)
        {
            std::string yaml = R"YAML(
Domain:
  Resolution: 16
  Size: [1.0, 1.0, 1.0]
  Periodic: ["x", "y", "z"]

Physics:
  Model: "IsothermalFlow"
  Representation: "Moment"
  Lattice: "D3Q19"
  ReconstructionOrder: 3
  Dynamics: "CentralMoment"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05

InitialCondition:
  type: "TaylorGreenVortex"
  u0: 0.01

Execution:
  MaxSteps: 20
  Backend: "Cuda"
  IOThreads: 1
  Convergence:
    Enabled: false
  Checkpoint:
    Enabled: false
    Restart: @@RESTART@@
    Interval: 1000
    Keep: 3
    Directory: "checkpoints"

Zones: []
)YAML";
            const std::string placeholder = "@@RESTART@@";
            yaml.replace(yaml.find(placeholder), placeholder.size(), restart ? "true" : "false");
            return yaml;
        }

        /// 保存步没有任何观察器命中，宿主层只会在编码前显式同步时更新；恢复后
        /// 运行到同一终点必须与不中断运行逐值一致。
        void expect_explicit_checkpoint_roundtrip(bool via_pipeline, const char *tag)
        {
#ifndef OPENCAL_ENABLE_CUDA
            (void)via_pipeline;
            (void)tag;
            GTEST_SKIP() << "CUDA backend is not compiled in";
#endif
#ifdef OPENCAL_ENABLE_CUDA
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0)
                GTEST_SKIP() << "no CUDA device is available";
#endif
            if (communication::MpiGuard::instance().enabled())
                GTEST_SKIP() << "the explicit checkpoint cases run on a single rank";

            const auto root = explicit_checkpoint_root(tag);
            const auto ref_out = root / "ref";
            const auto work_out = root / "work";
            const auto ref_cfg = root / "ref.yaml";
            const auto work_cfg = root / "work.yaml";
            const auto restart_cfg = root / "restart.yaml";
            {
                std::ofstream(ref_cfg, std::ios::binary | std::ios::trunc)
                    << explicit_checkpoint_yaml(false);
                std::ofstream(work_cfg, std::ios::binary | std::ios::trunc)
                    << explicit_checkpoint_yaml(false);
                std::ofstream(restart_cfg, std::ios::binary | std::ios::trunc)
                    << explicit_checkpoint_yaml(true);
            }

            {
                paramweave::Parameter ref_params;
                ref_params.load(ref_cfg.string());
                paramweave::Parameter work_params;
                work_params.load(work_cfg.string());
                paramweave::Parameter restart_params;
                restart_params.load(restart_cfg.string());

                auto reference = Simulation::init(ref_params.view(), "ckpt_case", ref_out.string());
                ASSERT_EQ(reference.run_to(12), RunStatus::Completed);

                {
                    auto work =
                        Simulation::init(work_params.view(), "ckpt_case", work_out.string());
                    ASSERT_EQ(work.run_to(5), RunStatus::Completed);
                    if (via_pipeline)
                    {
                        ASSERT_TRUE(
                            pipeline::save_checkpoint(work.assembly(), static_cast<core::Index>(5),
                                                      work.assembly().driver->current_parity(),
                                                      work.config().checkpoint, work.output_dir()));
                    }
                    else
                    {
                        ASSERT_TRUE(work.save_checkpoint());
                    }
                }

                auto restarted =
                    Simulation::init(restart_params.view(), "ckpt_case", work_out.string());
                EXPECT_EQ(restarted.assembly().driver->current_step(), static_cast<core::Index>(5));
                EXPECT_EQ(restarted.assembly().driver->current_parity(), 1);
                ASSERT_EQ(restarted.run_to(12), RunStatus::Completed);

                reference.assembly().scheme->sync_host_state();
                restarted.assembly().scheme->sync_host_state();

                auto &ref_state = reference.assembly()
                                      .blocks.front()
                                      .distributions.front()
                                      .moment_state<3>()
                                      .storage();
                auto &res_state = restarted.assembly()
                                      .blocks.front()
                                      .distributions.front()
                                      .moment_state<3>()
                                      .storage();
                EXPECT_EQ(ref_state.current_index(), res_state.current_index());
                representation::moment::MomentView<3> ref_view(
                    ref_state.state(ref_state.current_index()));
                representation::moment::MomentView<3> res_view(
                    res_state.state(res_state.current_index()));
                EXPECT_EQ(ref_view.num_nodes(), res_view.num_nodes());

                std::size_t mismatches = 0;
                for (core::Index i = 0; i < ref_view.num_nodes(); ++i)
                {
                    mismatches += ref_view.rho(i) != res_view.rho(i);
                    for (int d = 0; d < 3; ++d)
                        mismatches += ref_view.u(i, d) != res_view.u(i, d);
                    for (int c = 0; c < representation::moment::MomentLayout<3>::n_pi; ++c)
                        mismatches += ref_view.pi(i, c) != res_view.pi(i, c);
                }
                EXPECT_EQ(mismatches, 0u)
                    << (via_pipeline ? "pipeline::save_checkpoint" : "Simulation::save_checkpoint")
                    << " diverged from the uninterrupted run";
                EXPECT_EQ(reference.assembly().driver->current_step(),
                          static_cast<core::Index>(12));
                EXPECT_EQ(restarted.assembly().driver->current_step(),
                          static_cast<core::Index>(12));
                EXPECT_EQ(reference.assembly().driver->current_parity(),
                          restarted.assembly().driver->current_parity());
            }

            std::error_code ec;
            std::filesystem::remove_all(root, ec);
        }

    } // namespace

    TEST(MomentGpuParity, PublicSaveCheckpointRestoresGpuMomentRun)
    {
        expect_explicit_checkpoint_roundtrip(/*via_pipeline=*/false, "sim");
    }

    TEST(MomentGpuParity, PipelineSaveCheckpointRestoresGpuMomentRun)
    {
        expect_explicit_checkpoint_roundtrip(/*via_pipeline=*/true, "pipeline");
    }

    // ============================================================================
    //  基线吞吐：记录 MLUPS（不设门槛，S1 只建立读数）
    // ============================================================================

    TEST(MomentGpuParity, ReportsBaselineThroughput)
    {
        using Lattice = core::lattice::D3Q19;

        constexpr int n = 128;
        constexpr int steps = 20;

        auto gpu = make_tgv<Lattice>(n, 3, /*use_simd=*/true);
        std::string error;
        if (!gpu->enable_gpu(error))
            GTEST_SKIP() << error;

        // 预热一次，避免把内核首次启动的开销算进读数。
        step(*gpu);

        const auto start = std::chrono::steady_clock::now();
        run(*gpu, steps);
        const auto stop = std::chrono::steady_clock::now();

        const double seconds = std::chrono::duration<double>(stop - start).count();
        const double nodes = static_cast<double>(n) * n * n * static_cast<double>(steps);
        const double mlups = nodes / seconds / 1.0e6;

        RecordProperty("mlups", static_cast<int>(mlups));
        RecordProperty("seconds_per_step", seconds / steps);
        std::printf("[moment-gpu] %d^3 D3Q19 order3 CentralMoment: %.3f ms/step, "
                    "%.2f MLUPS (FP64)\n",
                    n, seconds / steps * 1e3, mlups);

        // 只要数字是有限正数就算记录成功；S1 没有吞吐门槛。
        EXPECT_TRUE(std::isfinite(mlups));
        EXPECT_GT(mlups, 0.0);

        // 顺手确认这一步的产物是有限值（否则吞吐读数没有意义）。
        gpu->sync_to_host();
        auto view = gpu->current_view();
        EXPECT_TRUE(std::isfinite(view.rho(0)));
    }

} // namespace opencal
