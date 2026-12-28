#include <OpenCAL/boundaries/moment/cut_link_wall.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace core = opencal::core;
namespace kernel = opencal::dynamics::relaxation;
using opencal::core::Index;

namespace
{
    /// Round-off budget of the build's compute precision.
    constexpr core::real_t kRoundoff =
        std::is_same_v<core::real_t, float> ? core::real_t(1e-5) : core::real_t(1e-12);
} // namespace

/// 后碰撞分布按块内固定大小缓冲重建，内核不得为整张网格常驻 Q 倍节点数的数组。
TEST(MomentKernel, GatherDoesNotKeepGridSizedPostBuffer)
{
    using L = core::lattice::D3Q19;
    const int n = 64;
    const Index n3 = static_cast<Index>(n) * n * n;
    std::vector<std::uint8_t> solid(n3, 0);

    opencal::dynamics::relaxation::MomentRelaxationKernel<L>::Grid g;
    g.nx = n;
    g.ny = n;
    g.nz = n;
    g.periodic = {true, true, true};

    opencal::dynamics::relaxation::MomentRelaxationKernel<L> kern(g, solid, 1.9);
    const std::size_t padded = static_cast<std::size_t>(n + 2) * static_cast<std::size_t>(n + 2) *
                               static_cast<std::size_t>(n + 2);
    EXPECT_EQ(kern.post_cache_bytes(), std::size_t{0});
    EXPECT_LT(kern.post_cache_bytes(),
              padded * static_cast<std::size_t>(L::Q) * sizeof(core::real_t));
}

TEST(MomentKernel, PreservesUniformFlowIn3D)
{
    using L = core::lattice::D3Q19;
    const int nx = 8, ny = 6, nz = 5;
    const Index n3 = static_cast<Index>(nx) * ny * nz;

    std::vector<std::uint8_t> solid(n3, 0);
    opencal::representation::moment::MomentStorage<3, opencal::core::real_t, opencal::core::real_t>
        storage(n3);

    const std::array<core::real_t, 3> u0{0.02, -0.01, 0.005};
    auto init = [&](opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                                opencal::core::real_t>
                        v)
    {
        for (Index n = 0; n < n3; ++n)
        {
            v.set_rho(n, 1.0);
            for (int d = 0; d < 3; ++d)
                v.set_u(n, d, u0[d]);
            for (int c = 0; c < 6; ++c)
                v.set_pi(n, c, 0.0);
        }
    };
    init(opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                     opencal::core::real_t>(storage.current()));
    init(opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                     opencal::core::real_t>(storage.next()));

    opencal::dynamics::relaxation::MomentRelaxationKernel<L>::Grid g;
    g.nx = nx;
    g.ny = ny;
    g.nz = nz;
    g.periodic = {true, true, true};

    opencal::dynamics::relaxation::MomentRelaxationKernel<L> kern(g, solid, 1.9);
    const auto nodes = kern.interior_nodes();
    EXPECT_EQ(nodes.size(), n3);

    for (int step = 0; step < 20; ++step)
    {
        opencal::representation::moment::MomentView<3, opencal::core::real_t, opencal::core::real_t>
            cur(storage.current());
        opencal::representation::moment::MomentView<3, opencal::core::real_t, opencal::core::real_t>
            nxt(storage.next());
        kern.stage_i_collide(cur);
        kern.stage_ii_gather(cur, nxt, nodes);
        storage.swap();
    }

    opencal::representation::moment::MomentView<3, opencal::core::real_t, opencal::core::real_t> v(
        storage.current());
    core::real_t err = core::real_t(0);
    for (Index n = 0; n < n3; ++n)
    {
        err = std::max(err, std::abs(v.rho(n) - core::real_t(1)));
        for (int d = 0; d < 3; ++d)
            err = std::max(err, std::abs(v.u(n, d) - u0[d]));
        for (int c = 0; c < 6; ++c)
            err = std::max(err, std::abs(v.pi(n, c)));
    }
    // A uniform flow is an exact fixed point, so what is left is the round-off
    // of one update per step accumulated over the loop.
    EXPECT_LT(err, kRoundoff);
}

TEST(MomentKernel, ThreeDimensionalWallStaysFinite)
{
    using L = core::lattice::D3Q19;
    const int nx = 10, ny = 8, nz = 6;
    const int sx = 4, sy = 4, sz = 3;
    const Index n3 = static_cast<Index>(nx) * ny * nz;

    auto idx3 = [&](int x, int y, int z) { return static_cast<Index>((z * ny + y) * nx + x); };

    std::vector<std::uint8_t> solid(n3, 0);
    solid[idx3(sx, sy, sz)] = 1;

    std::vector<core::SurfaceData> links;
    for (int i = 1; i <= 6; ++i) // D3Q19 axis directions
    {
        core::SurfaceData link;
        link.wall_idx = idx3(sx, sy, sz);
        link.fluid_idx = idx3(sx + L::c_at(i, 0), sy + L::c_at(i, 1), sz + L::c_at(i, 2));
        link.direction = i;
        link.q = 0.5;
        links.push_back(link);
    }

    opencal::representation::moment::MomentStorage<3, opencal::core::real_t, opencal::core::real_t>
        storage(n3);
    auto init = [&](opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                                opencal::core::real_t>
                        v)
    {
        for (Index n = 0; n < n3; ++n)
        {
            const bool is_solid = solid[n] != 0;
            v.set_rho(n, 1.0);
            v.set_u(n, 0, is_solid ? 0.0 : 0.02);
            v.set_u(n, 1, 0.0);
            v.set_u(n, 2, 0.0);
            for (int c = 0; c < 6; ++c)
                v.set_pi(n, c, 0.0);
        }
    };
    init(opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                     opencal::core::real_t>(storage.current()));
    init(opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                     opencal::core::real_t>(storage.next()));

    opencal::dynamics::relaxation::MomentRelaxationKernel<L>::Grid g;
    g.nx = nx;
    g.ny = ny;
    g.nz = nz;
    g.periodic = {true, true, true};

    opencal::dynamics::relaxation::MomentRelaxationKernel<L> kern(g, solid, 1.9);
    const auto nodes = kern.interior_nodes();

    std::vector<std::array<core::real_t, 3>> zone_wall_velocity;
    opencal::boundaries::moment::WallForceSink<3> sink;

    for (int step = 0; step < 20; ++step)
    {
        opencal::representation::moment::MomentView<3, opencal::core::real_t, opencal::core::real_t>
            cur(storage.current());
        opencal::representation::moment::MomentView<3, opencal::core::real_t, opencal::core::real_t>
            nxt(storage.next());
        kern.stage_i_collide(cur);
        kern.stage_ii_gather(cur, nxt, nodes);
        opencal::boundaries::moment::apply_cut_link_wall(kern, cur, nxt, links, solid,
                                                         zone_wall_velocity, sink);
        storage.swap();
    }

    opencal::representation::moment::MomentView<3, opencal::core::real_t, opencal::core::real_t> v(
        storage.current());
    for (Index n = 0; n < n3; ++n)
    {
        EXPECT_TRUE(std::isfinite(v.rho(n)));
        for (int d = 0; d < 3; ++d)
            EXPECT_TRUE(std::isfinite(v.u(n, d)));
        for (int c = 0; c < 6; ++c)
            EXPECT_TRUE(std::isfinite(v.pi(n, c)));
    }
    for (int d = 0; d < 3; ++d)
        EXPECT_TRUE(std::isfinite(sink.total.force[d]));

    // The solid node is never written, so it keeps its initial state.
    const Index wall = idx3(sx, sy, sz);
    EXPECT_DOUBLE_EQ(v.rho(wall), 1.0);
    for (int d = 0; d < 3; ++d)
        EXPECT_DOUBLE_EQ(v.u(wall, d), 0.0);
}

TEST(MomentKernel, ForceSplitAndZoneSumsAreConsistent)
{
    using L = core::lattice::D3Q19;
    const int nx = 10, ny = 8, nz = 6;
    const int sx = 4, sy = 4, sz = 3;
    const Index n3 = static_cast<Index>(nx) * ny * nz;

    auto idx3 = [&](int x, int y, int z) { return static_cast<Index>((z * ny + y) * nx + x); };

    std::vector<std::uint8_t> solid(n3, 0);
    solid[idx3(sx, sy, sz)] = 1;

    std::vector<core::SurfaceData> links;
    for (int i = 1; i <= 6; ++i)
    {
        core::SurfaceData link;
        link.wall_idx = idx3(sx, sy, sz);
        link.fluid_idx = idx3(sx + L::c_at(i, 0), sy + L::c_at(i, 1), sz + L::c_at(i, 2));
        link.direction = i;
        link.q = 0.5;
        link.zone_id = static_cast<std::int16_t>(i % 2);
        links.push_back(link);
    }

    opencal::representation::moment::MomentStorage<3, opencal::core::real_t, opencal::core::real_t>
        storage(n3);
    auto init = [&](opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                                opencal::core::real_t>
                        v)
    {
        for (Index n = 0; n < n3; ++n)
        {
            v.set_rho(n, 1.0);
            v.set_u(n, 0, 0.02);
            v.set_u(n, 1, 0.0);
            v.set_u(n, 2, 0.0);
            for (int c = 0; c < 6; ++c)
                v.set_pi(n, c, solid[n] ? 0.0 : 0.001 * (n % 7));
        }
    };
    init(opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                     opencal::core::real_t>(storage.current()));
    init(opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                     opencal::core::real_t>(storage.next()));

    opencal::dynamics::relaxation::MomentRelaxationKernel<L>::Grid g;
    g.nx = nx;
    g.ny = ny;
    g.nz = nz;
    g.periodic = {true, true, true};

    opencal::dynamics::relaxation::MomentRelaxationKernel<L> kern(g, solid, 1.9);
    const auto nodes = kern.interior_nodes();

    opencal::representation::moment::MomentView<3, opencal::core::real_t, opencal::core::real_t>
        cur(storage.current());
    opencal::representation::moment::MomentView<3, opencal::core::real_t, opencal::core::real_t>
        nxt(storage.next());
    std::vector<std::array<core::real_t, 3>> zone_wall_velocity;
    opencal::boundaries::moment::WallForceSink<3> sink;
    sink.reset();
    kern.stage_i_collide(cur);
    kern.stage_ii_gather(cur, nxt, nodes);
    opencal::boundaries::moment::apply_cut_link_wall(kern, cur, nxt, links, solid,
                                                     zone_wall_velocity, sink);

    const auto total = sink.total.force;
    const auto pressure = sink.total.pressure;
    const auto viscous = sink.total.viscous;
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(pressure[d] + viscous[d], total[d], 1e-12);

    std::array<core::real_t, 3> zone_sum{};
    for (int z = 0; z < 2; ++z)
    {
        const auto zt = sink.zone_force(z);
        const auto zp = sink.zone_pressure_force(z);
        const auto zv = sink.zone_viscous_force(z);
        for (int d = 0; d < 3; ++d)
        {
            EXPECT_NEAR(zp[d] + zv[d], zt[d], 1e-12);
            zone_sum[d] += zt[d];
        }
    }
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(zone_sum[d], total[d], 1e-12);
}

/// 壁面力的压力部分只能取平衡态里的各向同性项 w·rho，与速度无关；否则
/// 曲面上的 rho*u*u 会混进压差阻力，把它放大数倍。
TEST(MomentKernel, PressureSplitIgnoresVelocityTerms)
{
    using L = core::lattice::D3Q19;
    const int nx = 8, ny = 6, nz = 5;
    const int sx = 3;
    const Index n3 = static_cast<Index>(nx) * ny * nz;

    auto idx3 = [&](int x, int y, int z) { return static_cast<Index>((z * ny + y) * nx + x); };

    std::vector<std::uint8_t> solid(n3, 0);
    for (int z = 1; z < nz - 1; ++z)
        for (int y = 1; y < ny - 1; ++y)
            solid[idx3(sx, y, z)] = 1;

    // 一片法向为 x 的平面壁：每条 link 从壁指向 +x 的流体节点
    std::vector<core::SurfaceData> links;
    for (int z = 1; z < nz - 1; ++z)
        for (int y = 1; y < ny - 1; ++y)
        {
            core::SurfaceData link;
            link.wall_idx = idx3(sx, y, z);
            link.fluid_idx = idx3(sx + 1, y, z);
            link.direction = 1;
            link.q = 0.5;
            link.zone_id = 0;
            links.push_back(link);
        }

    opencal::dynamics::relaxation::MomentRelaxationKernel<L>::Grid g;
    g.nx = nx;
    g.ny = ny;
    g.nz = nz;
    g.periodic = {true, true, true};

    auto split_for = [&](core::real_t ux)
    {
        opencal::representation::moment::MomentStorage<3, opencal::core::real_t,
                                                       opencal::core::real_t>
            storage(n3);
        auto init = [&](opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                                    opencal::core::real_t>
                            v)
        {
            for (Index n = 0; n < n3; ++n)
            {
                v.set_rho(n, 1.0);
                v.set_u(n, 0, ux);
                v.set_u(n, 1, 0.0);
                v.set_u(n, 2, 0.0);
                for (int c = 0; c < 6; ++c)
                    v.set_pi(n, c, 0.0);
            }
        };
        init(opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                         opencal::core::real_t>(storage.current()));
        init(opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                         opencal::core::real_t>(storage.next()));

        opencal::dynamics::relaxation::MomentRelaxationKernel<L> kern(g, solid, 1.9);
        opencal::representation::moment::MomentView<3, opencal::core::real_t, opencal::core::real_t>
            cur(storage.current());
        opencal::representation::moment::MomentView<3, opencal::core::real_t, opencal::core::real_t>
            nxt(storage.next());
        std::vector<std::array<core::real_t, 3>> zone_wall_velocity;
        opencal::boundaries::moment::WallForceSink<3> sink;
        sink.reset();
        kern.stage_i_collide(cur);
        kern.stage_ii_gather(cur, nxt, kern.interior_nodes());
        opencal::boundaries::moment::apply_cut_link_wall(kern, cur, nxt, links, solid,
                                                         zone_wall_velocity, sink);
        return std::array<core::real_t, 6>{sink.total.pressure[0], sink.total.pressure[1],
                                           sink.total.pressure[2], sink.total.viscous[0],
                                           sink.total.force[0],    sink.total.force[1]};
    };

    const auto still = split_for(0.0);
    const auto moving = split_for(0.03);

    // 密度相同，压力部分必须与速度场无关
    EXPECT_NEAR(still[0], moving[0], kRoundoff);
    EXPECT_NEAR(still[1], moving[1], kRoundoff);
    // 每条 link 贡献 2·w·rho，方向沿 link 反向（-x）
    const core::real_t expected =
        -core::real_t(2) * L::w_at(1) * static_cast<core::real_t>(links.size());
    EXPECT_NEAR(still[0], expected, kRoundoff);
    // 分解仍须与总量自洽
    EXPECT_NEAR(moving[0] + moving[3], moving[4], kRoundoff);
}
