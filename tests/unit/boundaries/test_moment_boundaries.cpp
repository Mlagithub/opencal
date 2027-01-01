#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/moment/boundaries.hpp>
#include <OpenCAL/boundaries/moment/cut_link_wall.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace
{
    /// Round-off budget of the build's compute precision.  The values on this
    /// path travel through core::real_t, so an exact comparison only holds in
    /// a double-precision build.
    constexpr double kRealTol = std::is_same_v<opencal::core::real_t, float> ? 1e-6 : 1e-12;

    template <class A, class B> void expect_close(A a, B b)
    {
        EXPECT_NEAR(a, b, kRealTol);
    }
} // namespace

namespace mb = opencal::boundaries::moment;
using opencal::BoundaryKind;
namespace core = opencal::core;
namespace kernel = opencal::dynamics::relaxation;
using opencal::core::Index;

namespace
{

    constexpr int NX = 8;
    constexpr int NY = 6;
    constexpr int N = NX * NY;

    using Storage2 = opencal::representation::moment::MomentStorage<2, opencal::core::real_t,
                                                                    opencal::core::real_t>;
    using View2 = opencal::representation::moment::MomentView<2, opencal::core::real_t,
                                                              opencal::core::real_t>;
    using Ctx2 = mb::BoundaryContext<2, opencal::core::real_t, opencal::core::real_t>;

    constexpr double OMEGA = 1.9;

    void fill(Storage2 &s, double rho, double ux, double uy, double pi)
    {
        auto fill_view = [&](View2 v)
        {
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

    mb::BoundarySpec spec(BoundaryKind kind)
    {
        mb::BoundarySpec s;
        s.kind = kind;
        return s;
    }

    opencal::boundaries::BoundaryConstraint constraint_of(mb::BoundarySpec s)
    {
        return opencal::boundaries::make_boundary_constraint(std::move(s));
    }

    void apply_post(const opencal::boundaries::BoundaryConstraint &constraint, Storage2 &storage)
    {
        auto ctx = context(storage);
        mb::project_moment_boundary(constraint, ctx, opencal::StepStage::ApplyBoundary);
    }

} // namespace

TEST(MomentBoundaries, RegistryCreatesEveryKind)
{
    const std::array<BoundaryKind, 8> kinds{
        BoundaryKind::VelocityInlet,    BoundaryKind::ZeroGradientOutlet,
        BoundaryKind::ConvectiveOutlet, BoundaryKind::PressureOutlet,
        BoundaryKind::Symmetry,         BoundaryKind::Periodic,
        BoundaryKind::BounceBack,       BoundaryKind::MovingWall,
    };

    for (BoundaryKind kind : kinds)
    {
        mb::BoundarySpec s = spec(kind);
        if (kind == BoundaryKind::PressureOutlet)
            s.rho = 1.0;
        const auto constraint = constraint_of(s);
        EXPECT_EQ(constraint.spec.kind, kind);
        EXPECT_STREQ(opencal::boundaries::boundary_kind_name(constraint.spec.kind),
                     opencal::boundaries::boundary_kind_name(kind));
    }

    EXPECT_THROW(opencal::boundaries::parse_boundary_kind("NotAKind"), std::invalid_argument);
}

TEST(MomentBoundaries, RegistryWorksInThreeDimensions)
{
    using Storage3 = opencal::representation::moment::MomentStorage<3, opencal::core::real_t,
                                                                    opencal::core::real_t>;
    using View3 = opencal::representation::moment::MomentView<3, opencal::core::real_t,
                                                              opencal::core::real_t>;
    using Ctx3 = mb::BoundaryContext<3, opencal::core::real_t, opencal::core::real_t>;
    Storage3 storage(N);
    mb::BoundarySpec s = spec(BoundaryKind::BounceBack);
    const auto constraint = constraint_of(s);
    Ctx3 ctx{View3(storage.current()), View3(storage.next()), 1.0, OMEGA, 0};
    mb::project_moment_boundary(constraint, ctx, opencal::StepStage::ApplyBoundary);
    EXPECT_STREQ(opencal::boundaries::boundary_kind_name(constraint.spec.kind), "BounceBack");
}

TEST(MomentBoundaries, VelocityInletWritesPrescribedState)
{
    Storage2 storage(N);
    fill(storage, 9.0, 9.0, 9.0, 9.0);

    const Index node = 3 * NX + 2;
    mb::BoundarySpec s = spec(BoundaryKind::VelocityInlet);
    s.rho = 1.2;
    s.velocity = {0.3, -0.2, 0.0};
    s.patch.push_back({node, 0, false});

    apply_post(constraint_of(s), storage);

    View2 nxt(storage.next());
    expect_close(nxt.rho(node), 1.2);
    expect_close(nxt.u(node, 0), 0.3);
    expect_close(nxt.u(node, 1), -0.2);
    for (int c = 0; c < 3; ++c)
        expect_close(nxt.pi(node, c), 0.0);
}

TEST(MomentBoundaries, ZeroGradientCopiesDonor)
{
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

    mb::BoundarySpec s = spec(BoundaryKind::ZeroGradientOutlet);
    s.patch.push_back({node, donor, true});

    apply_post(constraint_of(s), storage);

    expect_close(nxt.rho(node), 1.5);
    expect_close(nxt.u(node, 0), 0.3);
    expect_close(nxt.u(node, 1), -0.4);
    expect_close(nxt.pi(node, 0), 0.01);
    expect_close(nxt.pi(node, 1), 0.02);
    expect_close(nxt.pi(node, 2), 0.03);
}

TEST(MomentBoundaries, ConvectiveBlendsOldAndDonor)
{
    Storage2 storage(N);
    fill(storage, 2.0, 0.0, 0.0, 0.0);

    const Index node = 1 * NX + 4;
    const Index donor = node + 1;

    View2 nxt(storage.next());
    nxt.set_rho(donor, 4.0);
    nxt.set_u(donor, 0, 0.6);
    nxt.set_u(donor, 1, 0.2);
    nxt.set_pi(donor, 0, 0.4);

    mb::BoundarySpec s = spec(BoundaryKind::ConvectiveOutlet);
    s.coefficient = 1.0;
    s.patch.push_back({node, donor, true});

    apply_post(constraint_of(s), storage);

    expect_close(nxt.rho(node), 3.0);
    expect_close(nxt.u(node, 0), 0.3);
    expect_close(nxt.u(node, 1), 0.1);
    expect_close(nxt.pi(node, 0), 0.2);
}

TEST(MomentBoundaries, PressureOutletPinsDensityAndCopiesDonor)
{
    Storage2 storage(N);
    fill(storage, 9.0, 9.0, 9.0, 9.0);

    const Index node = 2 * NX + 7;
    const Index donor = node - 1;
    const Index skipped = 4 * NX + 5;

    View2 nxt(storage.next());
    nxt.set_rho(donor, 1.5);
    nxt.set_u(donor, 0, 0.3);
    nxt.set_u(donor, 1, -0.4);
    nxt.set_pi(donor, 0, 0.01);
    nxt.set_pi(donor, 1, 0.02);
    nxt.set_pi(donor, 2, 0.03);

    mb::BoundarySpec s = spec(BoundaryKind::PressureOutlet);
    s.rho = 1.25;
    s.patch.push_back({node, donor, true});
    s.patch.push_back({skipped, 0, false});

    apply_post(constraint_of(s), storage);

    // The target density replaces the donor's density while momentum and
    // stress still come from the donor's next layer.
    expect_close(nxt.rho(node), 1.25);
    expect_close(nxt.u(node, 0), 0.3);
    expect_close(nxt.u(node, 1), -0.4);
    expect_close(nxt.pi(node, 0), 0.01);
    expect_close(nxt.pi(node, 1), 0.02);
    expect_close(nxt.pi(node, 2), 0.03);

    // A node without a donor is left alone rather than copying cell zero.
    expect_close(nxt.rho(skipped), 9.0);
    expect_close(nxt.u(skipped, 0), 9.0);
    expect_close(nxt.pi(skipped, 0), 9.0);
}

TEST(MomentBoundaries, PressureOutletRejectsNonPositiveTargetDensity)
{
    mb::BoundarySpec s = spec(BoundaryKind::PressureOutlet);
    s.rho = 0.0;
    s.patch.push_back({0, 1, true});

    // Constraint normalization guards direct construction even when the
    // assembly-time check is bypassed.
    EXPECT_THROW(constraint_of(s), std::invalid_argument);
}

TEST(MomentBoundaries, SymmetryMirrorsNormalComponent)
{
    Storage2 storage(N);
    fill(storage, 1.0, 0.0, 0.0, 0.0);

    const Index node = 0;
    const Index donor = NX;

    View2 nxt(storage.next());
    nxt.set_rho(donor, 1.1);
    nxt.set_u(donor, 0, 0.5);
    nxt.set_u(donor, 1, 0.7);
    nxt.set_pi(donor, 0, 0.2);  // xx
    nxt.set_pi(donor, 1, 0.05); // xy
    nxt.set_pi(donor, 2, 0.3);  // yy

    mb::BoundarySpec s = spec(BoundaryKind::Symmetry);
    s.axis = 0;
    s.patch.push_back({node, donor, true});

    apply_post(constraint_of(s), storage);

    expect_close(nxt.rho(node), 1.1);
    expect_close(nxt.u(node, 0), -0.5);
    expect_close(nxt.u(node, 1), 0.7);
    expect_close(nxt.pi(node, 0), 0.2);
    expect_close(nxt.pi(node, 1), -0.05);
    expect_close(nxt.pi(node, 2), 0.3);
}

TEST(MomentBoundaries, WriteFreeConditionsLeaveStateUntouched)
{
    Storage2 storage(N);
    fill(storage, 1.3, 0.2, -0.1, 0.07);

    std::vector<core::real_t> before;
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

    for (BoundaryKind kind : {BoundaryKind::Periodic, BoundaryKind::BounceBack})
        apply_post(constraint_of(spec(kind)), storage);

    View2 v(storage.next());
    std::size_t k = 0;
    for (Index n = 0; n < static_cast<Index>(N); ++n)
    {
        expect_close(v.rho(n), before[k++]);
        expect_close(v.u(n, 0), before[k++]);
        expect_close(v.u(n, 1), before[k++]);
        for (int c = 0; c < 3; ++c)
            expect_close(v.pi(n, c), before[k++]);
    }
}

TEST(MomentBoundaries, MovingWallAddsStreamwiseMomentum)
{
    using L = core::lattice::D2Q9;
    const int sx = 3, sy = 3;

    auto idx2 = [&](int x, int y) { return static_cast<Index>(y * NX + x); };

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

    auto run = [&](bool moving)
    {
        Storage2 storage(N);
        fill(storage, 1.0, 0.0, 0.0, 0.0);

        opencal::dynamics::relaxation::MomentRelaxationKernel<L>::Grid g;
        g.nx = NX;
        g.ny = NY;
        g.nz = 1;
        g.periodic = {true, true, true};

        opencal::dynamics::relaxation::MomentRelaxationKernel<L> kern(g, solid, OMEGA);

        std::vector<std::array<core::real_t, 2>> zone_wall_velocity;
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
        opencal::boundaries::moment::apply_cut_link_wall(kern, cur, nxt, links, solid,
                                                         zone_wall_velocity, sink);

        return std::array<core::real_t, 4>{
            nxt.u(idx2(sx + 1, sy), 0), // fluid on the +x side
            nxt.u(idx2(sx - 1, sy), 0), // fluid on the -x side
            nxt.u(idx2(sx, sy + 1), 0), // fluid above
            nxt.u(idx2(sx, sy - 1), 0), // fluid below
        };
    };

    const auto still = run(false);
    EXPECT_NEAR(still[0], 0.0, kRealTol);
    EXPECT_NEAR(still[1], 0.0, kRealTol);
    EXPECT_NEAR(still[2], 0.0, kRealTol);
    EXPECT_NEAR(still[3], 0.0, kRealTol);

    const auto moving = run(true);
    EXPECT_GT(moving[0], 1e-3); // wall drags fluid along +x on both sides
    EXPECT_GT(moving[1], 1e-3);
    EXPECT_NEAR(moving[2], 0.0, kRealTol); // no normal momentum off the axis
    EXPECT_NEAR(moving[3], 0.0, kRealTol);
}
