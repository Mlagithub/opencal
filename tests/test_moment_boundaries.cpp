#include <gtest/gtest.h>
#include <OpenCAL/boundaries/moment/boundaries.hpp>
#include <OpenCAL/boundaries/moment/cut_link_wall.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace mb = opencal::boundaries::moment;
namespace core = opencal::core;
namespace kernel = opencal::dynamics::relaxation;
using opencal::core::Index;

namespace
{

    constexpr int NX = 8;
    constexpr int NY = 6;
    constexpr int N = NX * NY;

    using Storage2 = opencal::representation::moment::MomentStorage<2, double, double>;
    using View2 = opencal::representation::moment::MomentView<2, double, double>;
    using Ctx2 = mb::BoundaryContext<2, double, double>;
    using Reg2 = mb::BoundaryRegistry<2, double, double>;

    constexpr double OMEGA = 1.9;

    void fill(Storage2 &s, double rho, double ux, double uy, double pi)
    {
        auto fill_view = [&](View2 v) {
            for (Index n = 0; n < static_cast<Index>(N); ++n)
            {
                v.set_rho(n, rho);
                v.set_u(n, 0, ux);
                v.set_u(n, 1, uy);
                for (int c = 0; c < 3; ++c)
                    v.set_pi(n, c, pi);
            }
        };
        fill_view(View2(s.current()));
        fill_view(View2(s.next()));
    }

    Ctx2 context(Storage2 &s)
    {
        return Ctx2{View2(s.current()), View2(s.next()), 1.0, OMEGA, 0};
    }

    mb::BoundarySpec spec(mb::BoundaryKind kind)
    {
        mb::BoundarySpec s;
        s.kind = kind;
        return s;
    }

} // namespace

TEST(MomentBoundaries, RegistryCreatesEveryKind)
{
    Reg2 reg;
    mb::register_builtin_boundaries(reg);

    const std::array<mb::BoundaryKind, 7> kinds{
        mb::BoundaryKind::VelocityInlet,
        mb::BoundaryKind::ZeroGradientOutlet,
        mb::BoundaryKind::ConvectiveOutlet,
        mb::BoundaryKind::Symmetry,
        mb::BoundaryKind::Periodic,
        mb::BoundaryKind::BounceBack,
        mb::BoundaryKind::MovingWall,
    };

    for (mb::BoundaryKind kind : kinds)
    {
        ASSERT_TRUE(reg.contains(kind));
        auto boundary = reg.create(kind, spec(kind));
        EXPECT_NE(boundary, nullptr);
        EXPECT_STREQ(boundary->name(), mb::to_string(kind));
    }

    EXPECT_THROW(reg.create("NotAKind", spec(mb::BoundaryKind::Periodic)),
                 std::invalid_argument);

    Reg2 empty;
    EXPECT_FALSE(empty.contains(mb::BoundaryKind::VelocityInlet));
    EXPECT_THROW(empty.create(mb::BoundaryKind::VelocityInlet,
                              spec(mb::BoundaryKind::VelocityInlet)),
                 std::runtime_error);
}

TEST(MomentBoundaries, RegistryWorksInThreeDimensions)
{
    mb::BoundaryRegistry<3, double, double> reg;
    mb::register_builtin_boundaries(reg);
    auto boundary = reg.create(mb::BoundaryKind::BounceBack,
                               spec(mb::BoundaryKind::BounceBack));
    EXPECT_NE(boundary, nullptr);
    EXPECT_STREQ(boundary->name(), "BounceBack");
}

TEST(MomentBoundaries, VelocityInletWritesPrescribedState)
{
    Reg2 reg;
    mb::register_builtin_boundaries(reg);

    Storage2 storage(N);
    fill(storage, 9.0, 9.0, 9.0, 9.0);

    const Index node = 3 * NX + 2;
    mb::BoundarySpec s = spec(mb::BoundaryKind::VelocityInlet);
    s.rho = 1.2;
    s.velocity = {0.3, -0.2, 0.0};
    s.patch.push_back({node, 0, false});

    auto boundary = reg.create(mb::BoundaryKind::VelocityInlet, s);
    auto ctx = context(storage);
    boundary->post_stream(ctx);

    View2 nxt(storage.next());
    EXPECT_DOUBLE_EQ(nxt.rho(node), 1.2);
    EXPECT_DOUBLE_EQ(nxt.u(node, 0), 0.3);
    EXPECT_DOUBLE_EQ(nxt.u(node, 1), -0.2);
    for (int c = 0; c < 3; ++c)
        EXPECT_DOUBLE_EQ(nxt.pi(node, c), 0.0);
}

TEST(MomentBoundaries, ZeroGradientCopiesDonor)
{
    Reg2 reg;
    mb::register_builtin_boundaries(reg);

    Storage2 storage(N);
    fill(storage, 1.0, 0.0, 0.0, 0.0);

    const Index node = 2 * NX + 7;
    const Index donor = node - 1;

    View2 nxt(storage.next());
    nxt.set_rho(donor, 1.5);
    nxt.set_u(donor, 0, 0.3);
    nxt.set_u(donor, 1, -0.4);
    nxt.set_pi(donor, 0, 0.01);
    nxt.set_pi(donor, 1, 0.02);
    nxt.set_pi(donor, 2, 0.03);

    mb::BoundarySpec s = spec(mb::BoundaryKind::ZeroGradientOutlet);
    s.patch.push_back({node, donor, true});

    auto boundary = reg.create(mb::BoundaryKind::ZeroGradientOutlet, s);
    auto ctx = context(storage);
    boundary->post_stream(ctx);

    EXPECT_DOUBLE_EQ(nxt.rho(node), 1.5);
    EXPECT_DOUBLE_EQ(nxt.u(node, 0), 0.3);
    EXPECT_DOUBLE_EQ(nxt.u(node, 1), -0.4);
    EXPECT_DOUBLE_EQ(nxt.pi(node, 0), 0.01);
    EXPECT_DOUBLE_EQ(nxt.pi(node, 1), 0.02);
    EXPECT_DOUBLE_EQ(nxt.pi(node, 2), 0.03);
}

TEST(MomentBoundaries, ConvectiveBlendsOldAndDonor)
{
    Reg2 reg;
    mb::register_builtin_boundaries(reg);

    Storage2 storage(N);
    fill(storage, 2.0, 0.0, 0.0, 0.0);

    const Index node = 1 * NX + 4;
    const Index donor = node + 1;

    View2 nxt(storage.next());
    nxt.set_rho(donor, 4.0);
    nxt.set_u(donor, 0, 0.6);
    nxt.set_u(donor, 1, 0.2);
    nxt.set_pi(donor, 0, 0.4);

    mb::BoundarySpec s = spec(mb::BoundaryKind::ConvectiveOutlet);
    s.coefficient = 1.0;
    s.patch.push_back({node, donor, true});

    auto boundary = reg.create(mb::BoundaryKind::ConvectiveOutlet, s);
    auto ctx = context(storage);
    boundary->post_stream(ctx);

    EXPECT_DOUBLE_EQ(nxt.rho(node), 3.0);
    EXPECT_DOUBLE_EQ(nxt.u(node, 0), 0.3);
    EXPECT_DOUBLE_EQ(nxt.u(node, 1), 0.1);
    EXPECT_DOUBLE_EQ(nxt.pi(node, 0), 0.2);
}

TEST(MomentBoundaries, SymmetryMirrorsNormalComponent)
{
    Reg2 reg;
    mb::register_builtin_boundaries(reg);

    Storage2 storage(N);
    fill(storage, 1.0, 0.0, 0.0, 0.0);

    const Index node = 0;
    const Index donor = NX;

    View2 nxt(storage.next());
    nxt.set_rho(donor, 1.1);
    nxt.set_u(donor, 0, 0.5);
    nxt.set_u(donor, 1, 0.7);
    nxt.set_pi(donor, 0, 0.2); // xx
    nxt.set_pi(donor, 1, 0.05); // xy
    nxt.set_pi(donor, 2, 0.3); // yy

    mb::BoundarySpec s = spec(mb::BoundaryKind::Symmetry);
    s.axis = 0;
    s.patch.push_back({node, donor, true});

    auto boundary = reg.create(mb::BoundaryKind::Symmetry, s);
    auto ctx = context(storage);
    boundary->post_stream(ctx);

    EXPECT_DOUBLE_EQ(nxt.rho(node), 1.1);
    EXPECT_DOUBLE_EQ(nxt.u(node, 0), -0.5);
    EXPECT_DOUBLE_EQ(nxt.u(node, 1), 0.7);
    EXPECT_DOUBLE_EQ(nxt.pi(node, 0), 0.2);
    EXPECT_DOUBLE_EQ(nxt.pi(node, 1), -0.05);
    EXPECT_DOUBLE_EQ(nxt.pi(node, 2), 0.3);
}

TEST(MomentBoundaries, WriteFreeConditionsLeaveStateUntouched)
{
    Reg2 reg;
    mb::register_builtin_boundaries(reg);

    Storage2 storage(N);
    fill(storage, 1.3, 0.2, -0.1, 0.07);

    std::vector<double> before;
    {
        View2 v(storage.next());
        for (Index n = 0; n < static_cast<Index>(N); ++n)
        {
            before.push_back(v.rho(n));
            before.push_back(v.u(n, 0));
            before.push_back(v.u(n, 1));
            for (int c = 0; c < 3; ++c)
                before.push_back(v.pi(n, c));
        }
    }

    for (mb::BoundaryKind kind :
         {mb::BoundaryKind::Periodic, mb::BoundaryKind::BounceBack})
    {
        auto boundary = reg.create(kind, spec(kind));
        auto ctx = context(storage);
        boundary->post_stream(ctx);
    }

    View2 v(storage.next());
    std::size_t k = 0;
    for (Index n = 0; n < static_cast<Index>(N); ++n)
    {
        EXPECT_DOUBLE_EQ(v.rho(n), before[k++]);
        EXPECT_DOUBLE_EQ(v.u(n, 0), before[k++]);
        EXPECT_DOUBLE_EQ(v.u(n, 1), before[k++]);
        for (int c = 0; c < 3; ++c)
            EXPECT_DOUBLE_EQ(v.pi(n, c), before[k++]);
    }
}

TEST(MomentBoundaries, MovingWallAddsStreamwiseMomentum)
{
    using L = core::lattice::D2Q9;
    const int sx = 3, sy = 3;

    auto idx2 = [&](int x, int y) {
        return static_cast<Index>(y * NX + x);
    };

    std::vector<std::uint8_t> solid(N, 0);
    solid[idx2(sx, sy)] = 1;

    std::vector<core::SurfaceData> links;
    for (int i = 1; i <= 4; ++i) // D2Q9 axis directions
    {
        core::SurfaceData link;
        link.wall_idx = idx2(sx, sy);
        link.fluid_idx = idx2(sx + L::c_at(i, 0), sy + L::c_at(i, 1));
        link.direction = i;
        link.q = 0.5;
        link.zone_id = 1;
        links.push_back(link);
    }

    auto run = [&](bool moving) {
        Storage2 storage(N);
        fill(storage, 1.0, 0.0, 0.0, 0.0);

        opencal::dynamics::relaxation::MomentRelaxationKernel<L>::Grid g;
        g.nx = NX;
        g.ny = NY;
        g.nz = 1;
        g.periodic = {true, true, true};

        opencal::dynamics::relaxation::MomentRelaxationKernel<L> kern(g, solid, OMEGA);

        std::vector<std::array<double, 2>> zone_wall_velocity;
        if (moving)
        {
            zone_wall_velocity.resize(2);
            zone_wall_velocity[1] = {0.05, 0.0};
        }

        const auto nodes = kern.interior_nodes();
        View2 cur(storage.current());
        View2 nxt(storage.next());
        kern.stage_i_collide(cur);
        kern.stage_ii_gather(cur, nxt, nodes);
        opencal::boundaries::moment::WallForceSink<2> sink;
        opencal::boundaries::moment::apply_cut_link_wall(
            kern, cur, nxt, links, solid, zone_wall_velocity, sink);

        return std::array<double, 4>{
            nxt.u(idx2(sx + 1, sy), 0),  // fluid on the +x side
            nxt.u(idx2(sx - 1, sy), 0),  // fluid on the -x side
            nxt.u(idx2(sx, sy + 1), 0),  // fluid above
            nxt.u(idx2(sx, sy - 1), 0),  // fluid below
        };
    };

    const auto still = run(false);
    EXPECT_NEAR(still[0], 0.0, 1e-14);
    EXPECT_NEAR(still[1], 0.0, 1e-14);
    EXPECT_NEAR(still[2], 0.0, 1e-14);
    EXPECT_NEAR(still[3], 0.0, 1e-14);

    const auto moving = run(true);
    EXPECT_GT(moving[0], 1e-3); // wall drags fluid along +x on both sides
    EXPECT_GT(moving[1], 1e-3);
    EXPECT_NEAR(moving[2], 0.0, 1e-14); // no normal momentum off the axis
    EXPECT_NEAR(moving[3], 0.0, 1e-14);
}
