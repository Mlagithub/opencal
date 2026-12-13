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

#include <gtest/gtest.h>

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace opencal {
namespace {

constexpr core::real_t kOmega = 1.9;
constexpr double kU0 = 0.05;
constexpr double kPi = 3.14159265358979323846;

template <class Lattice>
using Engine = scheme::HOMEEngine<Lattice>;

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

    sim->initialize([n](int gx, int gy, int gz, auto view, core::Index idx) {
        const double x = 2.0 * kPi * (gx + 0.5) / n;
        const double y = 2.0 * kPi * (gy + 0.5) / n;
        const double z = 2.0 * kPi * (gz + 0.5) / n;

        view.set_rho(idx, 1.0);
        if constexpr (dim == 2) {
            view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y));
            view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y));
        } else {
            view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y) * std::cos(z));
            view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y) * std::cos(z));
            view.set_u(idx, 2, 0.0);
        }
        for (int c = 0;
             c < opencal::representation::moment::MomentLayout<dim>::n_pi; ++c)
            view.set_pi(idx, c, 0.0);
    });
    return sim;
}

/// 一个完整时间步，与 MomentScheme 的 schedule 同序。
template <class Lattice>
void step(Engine<Lattice> &sim)
{
    sim.begin_step();
    sim.collide_emit_pass();
    sim.exchange_stage();
    sim.stream_commit_pass();
    sim.commit_force();
    sim.swap_stage();
}

template <class Lattice>
void run(Engine<Lattice> &sim, int steps)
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
template <class Lattice>
Diff compare_states(Engine<Lattice> &lhs, Engine<Lattice> &rhs)
{
    lhs.sync_to_host();
    rhs.sync_to_host();

    auto a = lhs.current_view();
    auto b = rhs.current_view();
    const core::Index n = a.num_nodes();

    double max_abs = 0.0;
    double num = 0.0;
    double den = 0.0;
    auto acc = [&](double va, double vb) {
        const double d = va - vb;
        max_abs = std::max(max_abs, std::fabs(d));
        num += d * d;
        den += vb * vb;
    };

    for (core::Index i = 0; i < n; ++i) {
        acc(a.rho(i), b.rho(i));
        for (int d = 0; d < Lattice::D; ++d)
            acc(a.u(i, d), b.u(i, d));
        for (int c = 0;
             c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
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
    std::printf("[parity] 100 步：rel L2 = %.3e，max|Δ| = %.3e\n", diff.rel_l2,
                diff.max_abs);
    EXPECT_LT(diff.rel_l2, 1e-10) << "100 步相对 L2 " << diff.rel_l2
                                  << "，最大绝对误差 " << diff.max_abs;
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
    for (core::Index i = 0; i < a.num_nodes(); ++i) {
        // 逐位比较：ASSERT_EQ 会被 assertor 的同名三参宏抢走，这里用
        // ASSERT_TRUE 直接比。
        const double ra = a.rho(i);
        const double rb = b.rho(i);
        ASSERT_TRUE(ra == rb);
        for (int d = 0; d < Lattice::D; ++d) {
            const double ua = a.u(i, d);
            const double ub = b.u(i, d);
            ASSERT_TRUE(ua == ub);
        }
        for (int c = 0;
             c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
             ++c) {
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

namespace {

/// 一个带球算例的几何：球心偏离域中心（避免净力被对称性消掉，否则力的相对
/// 误差没有意义），半径 r 以内为固体。cut link 由固体点到流体方向的相邻对直接
/// 给出（q 可指定），与 preprocessing 生成的是同一类数据，两侧共用同一张表，
/// 因此对拍只比较实现差异。
template <class Lattice>
std::unique_ptr<Engine<Lattice>> make_walled_sphere(int n, double radius,
                                                    double q, int order,
                                                    bool use_simd)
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
                               static_cast<core::Index>(n) *
                                   static_cast<core::Index>(z))] = 1;
            }

    const auto index_of = [n, nz](int x, int y, int z) {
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
                    if (fx < 0 || fx >= n || fy < 0 || fy >= n || fz < 0 ||
                        fz >= nz)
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

    sim->initialize([n](int gx, int gy, int gz, auto view, core::Index idx) {
        const double x = 2.0 * kPi * (gx + 0.5) / n;
        const double y = 2.0 * kPi * (gy + 0.5) / n;
        const double z = 2.0 * kPi * (gz + 0.5) / n;
        view.set_rho(idx, 1.0);
        view.set_u(idx, 0, kU0 * std::sin(x) * std::cos(y));
        view.set_u(idx, 1, -kU0 * std::cos(x) * std::sin(y));
        if constexpr (Engine<Lattice>::dim == 3)
            view.set_u(idx, 2, kU0 * std::sin(z) * std::cos(x) * 0.5);
        for (int c = 0;
             c < opencal::representation::moment::MomentLayout<
                     Engine<Lattice>::dim>::n_pi;
             ++c)
            view.set_pi(idx, c, 0.0);
    });
    return sim;
}

/// 壁面力与 CPU 的相对误差（设备侧是固定模式的树形归约，顺序与 CPU 不同）。
template <class Lattice>
Diff compare_force(Engine<Lattice> &lhs, Engine<Lattice> &rhs)
{
    const auto &fa = lhs.force();
    const auto &fb = rhs.force();
    double max_abs = 0.0;
    double num = 0.0;
    double den = 0.0;
    const auto acc = [&](double va, double vb) {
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

} // namespace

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
    std::printf("[parity] 球壁单步：max|Δ| = %.3e，力 rel L2 = %.3e\n",
                state.max_abs, force.rel_l2);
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
    std::printf("[parity] 球壁 60 步：rel L2 = %.3e，力 rel L2 = %.3e\n",
                state.rel_l2, force.rel_l2);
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
    std::printf("[parity] 插值壁（q=0.3）：max|Δ| = %.3e，力 rel L2 = %.3e\n",
                state.max_abs, force.rel_l2);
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
    std::printf("[parity] 2D 圆柱 20 步：max|Δ| = %.3e，力 rel L2 = %.3e\n",
                state.max_abs, force.rel_l2);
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
    for (core::Index i = 0; i < a.num_nodes(); ++i) {
        ASSERT_TRUE(a.rho(i) == b.rho(i));
        for (int d = 0; d < Lattice::D; ++d)
            ASSERT_TRUE(a.u(i, d) == b.u(i, d));
        for (int c = 0;
             c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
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

TEST(MomentGpuParity, RejectsCumulantCollision)
{
    using Lattice = core::lattice::D3Q19;
    using Sgs = opencal::dynamics::relaxation::NoSgs;

    typename Engine<Lattice>::grid_t grid;
    grid.nx = 8;
    grid.ny = 8;
    grid.nz = 8;
    grid.periodic = {true, true, true};
    std::vector<std::uint8_t> solid(8 * 8 * 8, 0);
    std::vector<core::SurfaceData> links;

    Engine<Lattice> sim(grid, solid, links, kOmega);
    auto collision = dynamics::make_moment_collision<
        Lattice, core::real_t, core::real_t, Sgs, false>(
        "Cumulant", kOmega, Sgs{},
        core::span<const std::uint8_t>(solid.data(), solid.size()));
    sim.kernel().set_collision(std::move(collision), "Cumulant");

    std::string error;
    EXPECT_FALSE(sim.enable_gpu(error));
    EXPECT_NE(error.find("Cumulant"), std::string::npos) << error;
}

// ============================================================================
//  S2-③：非周期面（入口 / 零梯度出口 / 对流出口）
// ============================================================================
//
//  这里的对拍走完整的 MomentScheme：同一份 BoundarySpec 分别交给 CPU 方案
//  （post_stream sweep）与设备方案（gather 末尾的补丁内核），因此同时验证补丁
//  内核、scheme 的下发时机与壁面之后的先后顺序。

namespace {

/// scheme 持有 perf registry 的引用，测试里用函数静态对象给它一个长寿的宿主。
pipeline::PerformanceRegistry &test_perf()
{
    static pipeline::PerformanceRegistry registry;
    return registry;
}

/// 一个沿 x 的通道：x=0 是速度入口，x=nx-1 是出口（零梯度或对流），其余周期。
/// 补丁节点与 preprocessing 的 patch_from_zone 同构：入口只有 node，出口的
/// donor 向内部退一格。
template <class Lattice>
std::unique_ptr<scheme::MomentScheme<Lattice>> make_open_channel(
    int nx, int ny, int nz, bool convective, core::real_t coefficient, int order,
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
    sim->initialize([ny, nz](int, int gy, int gz, auto view, core::Index idx) {
        const double y = 2.0 * kPi * (gy + 0.5) / ny;
        const double z = dim == 3 ? 2.0 * kPi * (gz + 0.5) / nz : 0.0;
        view.set_rho(idx, 1.0);
        view.set_u(idx, 0, kU0 * (1.0 + 0.1 * std::sin(y) *
                                            (dim == 3 ? std::cos(z) : 1.0)));
        view.set_u(idx, 1, kU0 * 0.05 * std::sin(y));
        if constexpr (dim == 3)
            view.set_u(idx, 2, kU0 * 0.05 * std::sin(z));
        for (int c = 0;
             c < opencal::representation::moment::MomentLayout<dim>::n_pi; ++c)
            view.set_pi(idx, c, 0.0);
    });

    if (enable_device && !sim->enable_gpu(error))
        return nullptr;

    auto scheme = std::make_unique<scheme::MomentScheme<Lattice>>(
        std::move(sim), test_perf());

    boundaries::moment::BoundarySpec inlet;
    inlet.name = "VelocityInlet";
    inlet.velocity = {kU0, 0, 0};
    inlet.rho = 1.0;
    inlet.axis = 0;
    inlet.wall_dir = 1;
    inlet.zone_id = 0;

    boundaries::moment::BoundarySpec outlet;
    outlet.name = convective ? "ConvectiveOutlet" : "ZeroGradientOutlet";
    outlet.coefficient = coefficient;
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

    scheme->add_boundary(BoundaryKind::VelocityInlet, inlet);
    scheme->add_boundary(convective ? BoundaryKind::ConvectiveOutlet
                                    : BoundaryKind::ZeroGradientOutlet,
                         outlet);
    return scheme;
}

template <class Lattice>
void run_scheme(scheme::MomentScheme<Lattice> &sim, int steps)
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
    auto gpu = make_open_channel<Lattice>(16, 8, 8, false, 1.0, 3,
                                          /*use_simd=*/true,
                                          /*enable_device=*/true, error);
    if (!gpu)
        GTEST_SKIP() << error;
    auto cpu = make_open_channel<Lattice>(16, 8, 8, false, 1.0, 3,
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
    EXPECT_LT(single.max_abs, 1e-13) << "非周期面单步最大绝对误差 "
                                     << single.max_abs;
    EXPECT_LT(many.rel_l2, 1e-10) << "非周期面 50 步相对 L2 " << many.rel_l2;
}

TEST(MomentGpuParity, ConvectiveOutletMatchesCpuTwoDimensional)
{
    using Lattice = core::lattice::D2Q9;

    std::string error;
    auto gpu = make_open_channel<Lattice>(32, 16, 1, true, core::real_t(0.6), 3,
                                          /*use_simd=*/true,
                                          /*enable_device=*/true, error);
    if (!gpu)
        GTEST_SKIP() << error;
    auto cpu = make_open_channel<Lattice>(32, 16, 1, true, core::real_t(0.6), 3,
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
    EXPECT_LT(single.max_abs, 1e-13) << "对流出口单步最大绝对误差 "
                                     << single.max_abs;
    EXPECT_LT(many.rel_l2, 1e-10) << "对流出口 31 步相对 L2 " << many.rel_l2;
}

TEST(MomentGpuParity, OpenFaceRunsAreBitwiseIdentical)
{
    using Lattice = core::lattice::D3Q19;

    std::string error;
    auto first = make_open_channel<Lattice>(16, 8, 8, true, core::real_t(1.5), 3,
                                            /*use_simd=*/true,
                                            /*enable_device=*/true, error);
    if (!first)
        GTEST_SKIP() << error;
    auto second = make_open_channel<Lattice>(16, 8, 8, true, core::real_t(1.5),
                                             3, /*use_simd=*/true,
                                             /*enable_device=*/true, error);
    if (!second)
        GTEST_SKIP() << error;

    run_scheme(*first, 15);
    run_scheme(*second, 15);

    first->engine().sync_to_host();
    second->engine().sync_to_host();

    auto a = first->engine().current_view();
    auto b = second->engine().current_view();
    for (core::Index i = 0; i < a.num_nodes(); ++i) {
        ASSERT_TRUE(a.rho(i) == b.rho(i));
        for (int d = 0; d < Lattice::D; ++d)
            ASSERT_TRUE(a.u(i, d) == b.u(i, d));
        for (int c = 0;
             c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
             ++c)
            ASSERT_TRUE(a.pi(i, c) == b.pi(i, c));
    }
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

    const double seconds =
        std::chrono::duration<double>(stop - start).count();
    const double nodes =
        static_cast<double>(n) * n * n * static_cast<double>(steps);
    const double mlups = nodes / seconds / 1.0e6;

    RecordProperty("mlups", static_cast<int>(mlups));
    RecordProperty("seconds_per_step", seconds / steps);
    std::printf(
        "[moment-gpu] %d^3 D3Q19 order3 CentralMoment: %.3f ms/step, "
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
