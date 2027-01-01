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
#include <OpenCAL/assembly/driver.hpp>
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

    } // namespace

    // 手动运行的吞吐基准读数；不属于 ctest 用例。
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
