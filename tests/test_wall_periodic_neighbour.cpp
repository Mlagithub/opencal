#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_context.hpp>
#include <OpenCAL/boundaries/pdf/wall/bounce_back.hpp>
#include <OpenCAL/boundaries/pdf/wall/interpolated_bb.hpp>
#include <OpenCAL/boundaries/pdf/wall/moving_wall.hpp>
#include <OpenCAL/boundaries/pdf/wall/moving_wall_op.hpp>
#include <OpenCAL/boundaries/pdf/wall/partial_bb.hpp>
#include <OpenCAL/boundaries/pdf/wall/specular_reflection.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/interfaces/IBoundaryCondition.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <gtest/gtest.h>

#include <array>
#include <unordered_map>
#include <vector>

namespace opencal
{
    namespace
    {

        using Lattice = core::lattice::D2Q9;
        using core::Index;

        constexpr Index kNx = 4;
        constexpr Index kNy = 4;
        constexpr Index kN = kNx * kNy;

        constexpr int kDiagPxPy = 5; // {+1, +1}
        constexpr int kDiagMxPy = 6; // {-1, +1}
        constexpr int kMx = 3;       // {-1,  0}

        Index at(Index x, Index y)
        {
            return x + y * kNx;
        }

        int dir_of(int cx, int cy)
        {
            for (int d = 0; d < Lattice::Q; ++d)
                if (Lattice::c[d][0] == cx && Lattice::c[d][1] == cy)
                    return d;
            return -1;
        }

        /// 4×4 周期 x 网格：底排是壁面，其余是流体。
        struct PeriodicWallGrid
        {
            std::array<core::real_t, Lattice::Q * kN> pdfs{};
            domain::FlagField flags{kN};
            std::array<Index, kNx> wall{at(0, 0), at(1, 0), at(2, 0), at(3, 0)};
            std::array<core::real_t, kN> rho{};
            std::array<core::real_t, kN> ux{};
            std::array<core::real_t, kN> uy{};
            std::array<core::real_t, kN> uz{};

            explicit PeriodicWallGrid(bool periodic_x) : per_x(periodic_x)
            {
                for (Index idx : wall)
                    flags.set_flag(idx, NodeFlag::SOLID_BOUNCE_BACK);
                rho.fill(1.0);
            }

            representation::pdf::PdfView<Lattice> view()
            {
                return representation::pdf::PdfView<Lattice>(pdfs.data(), kN, kNx, kNy, 1, per_x,
                                                             false, false);
            }

            representation::pdf::MacroView macro()
            {
                return representation::pdf::MacroView(rho.data(), ux.data(), uy.data(), uz.data(),
                                                      kN, kNx, kNy, 1, per_x, false, false);
            }

            bool per_x;
        };

        core::span<const Index> wall_span(PeriodicWallGrid &grid)
        {
            return core::span<const Index>(grid.wall.data(), grid.wall.size());
        }

        boundaries::BoundaryConstraint wall_constraint(
            BoundaryKind kind, const PeriodicWallGrid &grid,
            const std::array<core::real_t, 3> &velocity = {})
        {
            boundaries::BoundarySpec spec;
            spec.kind = kind;
            spec.velocity = velocity;
            for (const Index node : grid.wall)
                spec.patch.push_back({node, 0, false});
            return boundaries::make_boundary_constraint(spec);
        }

        boundaries::pdf::PdfBoundaryContext<Lattice> make_context(PeriodicWallGrid &grid,
                                                                  int parity = 0)
        {
            return boundaries::pdf::PdfBoundaryContext<Lattice>{
                opencal::representation::pdf::PdfStateLayer<Lattice>(grid.view()),
                grid.macro(),
                grid.flags,
                kNx,
                kNy,
                1,
                parity,
                0,
                nullptr};
        }

        TEST(WallPeriodicNeighbour, BounceBackWritesWrappedDiagonalAtLeftEdge)
        {
            PeriodicWallGrid grid(true);
            auto pdfs = grid.view();
            const core::real_t incoming = 3.25;
            pdfs.f(at(3, 1), Lattice::opp_at(kDiagMxPy), 0) = incoming;

            const auto constraint = wall_constraint(BoundaryKind::BounceBack, grid);
            auto ctx = make_context(grid);
            boundaries::pdf::wall::project_bounce_back(constraint, ctx);

            // x=0 的 (-1,+1) 必须回绕到 x=3；不回绕时该方向被跳过，值保持 0。
            EXPECT_NEAR(pdfs.f(at(0, 0), kDiagMxPy, 0), incoming, 1e-12);
            // (-1,0) 回绕后落在仍是壁面的 (3,0)，不应写入。
            EXPECT_DOUBLE_EQ(pdfs.f(at(0, 0), kMx, 0), 0.0);
            // x=3 的 (+1,+1) 回绕到 x=0。
            pdfs.f(at(0, 1), Lattice::opp_at(kDiagPxPy), 0) = 4.5;
            boundaries::pdf::wall::project_bounce_back(constraint, ctx);
            EXPECT_NEAR(pdfs.f(at(3, 0), kDiagPxPy, 0), 4.5, 1e-12);
        }

        TEST(WallPeriodicNeighbour, BounceBackSkipsWrappedDiagonalWithoutPeriodicity)
        {
            PeriodicWallGrid grid(false);
            auto pdfs = grid.view();
            pdfs.f(at(3, 1), Lattice::opp_at(kDiagMxPy), 0) = 3.25;

            const auto constraint = wall_constraint(BoundaryKind::BounceBack, grid);
            auto ctx = make_context(grid);
            boundaries::pdf::wall::project_bounce_back(constraint, ctx);

            // 非周期轴越界就是没有邻居，不能读到对侧节点。
            EXPECT_DOUBLE_EQ(pdfs.f(at(0, 0), kDiagMxPy, 0), 0.0);
        }

        TEST(WallPeriodicNeighbour, MovingWallWritesWrappedDiagonalAtLeftEdge)
        {
            PeriodicWallGrid grid(true);
            auto pdfs = grid.view();
            const core::real_t incoming = 3.25;
            pdfs.f(at(3, 1), Lattice::opp_at(kDiagMxPy), 0) = incoming;

            const auto constraint =
                wall_constraint(BoundaryKind::MovingWall, grid, {0.1, 0.0, 0.0});
            auto ctx = make_context(grid);
            boundaries::pdf::wall::project_moving_wall(constraint, ctx);

            boundaries::pdf::wall::MovingWallOp<Lattice> op;
            op.wall_u[0] = 0.1;
            op.wall_u[1] = 0.0;
            op.wall_u[2] = 0.0;
            const core::real_t expected = op.apply(kDiagMxPy, incoming, 1.0);

            EXPECT_NEAR(pdfs.f(at(0, 0), kDiagMxPy, 0), expected, 1e-12);
            EXPECT_DOUBLE_EQ(pdfs.f(at(0, 0), kMx, 0), 0.0);
        }

        TEST(WallPeriodicNeighbour, InterpolatedBbWrapsSecondFluidNeighbour)
        {
            PeriodicWallGrid grid(true);
            auto pdfs = grid.view();

            const Index wall = at(0, 0);
            const Index fluid = at(0, 1);
            std::unordered_map<Index, std::vector<core::SurfaceData>> links;
            core::SurfaceData link;
            link.wall_idx = wall;
            link.fluid_idx = fluid;
            link.direction = kDiagMxPy;
            link.q = 0.25; // 近壁插值：f_opp(fluid) 与 f_opp(fluid + c_i)
            links[wall].push_back(link);

            pdfs.f(fluid, Lattice::opp_at(kDiagMxPy), 0) = 2.0;
            // fluid 在 x=0，c_i=(-1,+1)，第二个流体邻居回绕到 (3,2)。
            pdfs.f(at(3, 2), Lattice::opp_at(kDiagMxPy), 0) = 5.0;

            auto ctx = make_context(grid);
            ctx.cut_links = &links;
            boundaries::pdf::wall::project_interpolated_bounce_back<Lattice>(links, ctx);

            EXPECT_NEAR(pdfs.f(wall, kDiagMxPy, 0), 3.5, 1e-12);
        }

        TEST(WallPeriodicNeighbour, PartialBbWritesWrappedDiagonalAtLeftEdge)
        {
            PeriodicWallGrid grid(true);
            auto pdfs = grid.view();
            const int refl = dir_of(-1, -1);
            ASSERT_TRUE(refl >= 0);
            pdfs.f(at(3, 1), Lattice::opp_at(kDiagMxPy), 0) = 2.0;
            pdfs.f(at(3, 1), refl, 0) = 4.0;

            constexpr core::real_t kPartialFraction = core::real_t(0.5);
            boundaries::pdf::wall::project_partial_bounce_back<Lattice>(
                pdfs, grid.flags, wall_span(grid), kPartialFraction, core::FaceDirection::YPos, 0);

            // 0.5 反弹 + 0.5 镜面：回绕到 (3,1) 的流体邻居同时提供两项。
            EXPECT_NEAR(pdfs.f(at(0, 0), kDiagMxPy, 0), 3.0, 1e-12);
        }

        TEST(WallPeriodicNeighbour, SpecularReflectionWritesWrappedDiagonalAtLeftEdge)
        {
            PeriodicWallGrid grid(true);
            auto pdfs = grid.view();
            const int refl = dir_of(-1, -1);
            ASSERT_TRUE(refl >= 0);
            pdfs.f(at(3, 1), refl, 0) = 7.0;

            boundaries::pdf::wall::project_specular_reflection<Lattice>(
                pdfs, grid.flags, wall_span(grid), core::FaceDirection::YNeg, 0);

            EXPECT_NEAR(pdfs.f(at(0, 0), kDiagMxPy, 0), 7.0, 1e-12);
        }

        TEST(WallPeriodicNeighbour, SpecularReflectionSkipsWrappedDiagonalWithoutPeriodicity)
        {
            PeriodicWallGrid grid(false);
            auto pdfs = grid.view();
            const int refl = dir_of(-1, -1);
            ASSERT_TRUE(refl >= 0);
            pdfs.f(at(3, 1), refl, 0) = 7.0;

            boundaries::pdf::wall::project_specular_reflection<Lattice>(
                pdfs, grid.flags, wall_span(grid), core::FaceDirection::YNeg, 0);

            EXPECT_DOUBLE_EQ(pdfs.f(at(0, 0), kDiagMxPy, 0), 0.0);
        }

    } // namespace
} // namespace opencal
