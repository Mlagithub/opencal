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


    TEST(ProbeGeometry, LineAlongYKeepsTransverseAxisIndex)
    {
        TestField field(4, 3, 1);
        auto macro = view_of(field, 4, 3, 1);

        LineSpec spec;
        spec.axis = 1;
        spec.x = 2;
        const auto nodes = ProbeGeometry::from_macro(macro).line_nodes(spec);

        EXPECT_EQ(nodes, (std::vector<Index>{2, 6, 10}));
    }

    TEST(ProbeGeometry, LineRangeClipsToRequestedSegment)
    {
        TestField field(4, 3, 1);
        auto macro = view_of(field, 4, 3, 1);

        LineSpec spec;
        spec.axis = 0;
        spec.y = 1;
        spec.start = 1;
        spec.end = 2;
        const auto nodes = ProbeGeometry::from_macro(macro).line_nodes(spec);

        EXPECT_EQ(nodes, (std::vector<Index>{5, 6}));
    }

    TEST(ProbeGeometry, LineRejectsOutOfRangeTransverseIndex)
    {
        TestField field(4, 3, 1);
        auto macro = view_of(field, 4, 3, 1);

        LineSpec spec;
        spec.axis = 1;
        spec.x = 4;
        EXPECT_THROW(ProbeGeometry::from_macro(macro).line_nodes(spec), std::exception);
    }

    TEST(ProbeGeometry, LineRejectsRangeBeyondAxisExtent)
    {
        TestField field(4, 3, 1);
        auto macro = view_of(field, 4, 3, 1);

        LineSpec spec;
        spec.axis = 1;
        spec.start = 0;
        spec.end = 3;
        EXPECT_THROW(ProbeGeometry::from_macro(macro).line_nodes(spec), std::exception);
    }

    // ── Plane geometry ───────────────────────────────────────────────────

    TEST(ProbeGeometry, PlanePerpendicularToZIsContiguousSlab)
    {
        TestField field(4, 3, 2);
        auto macro = view_of(field, 4, 3, 2);

        PlaneSpec spec;
        spec.axis = 2;
        spec.pos = 1;
        const auto nodes = ProbeGeometry::from_macro(macro).plane_nodes(spec);

        EXPECT_EQ(nodes.size(), 12u);
        EXPECT_EQ(nodes.front(), 12u);
        EXPECT_EQ(nodes.back(), 23u);
    }

    TEST(ProbeGeometry, PlanePerpendicularToXSelectsOneColumnPerLayer)
    {
        TestField field(4, 3, 2);
        auto macro = view_of(field, 4, 3, 2);

        PlaneSpec spec;
        spec.axis = 0;
        spec.pos = 2;
        const auto nodes = ProbeGeometry::from_macro(macro).plane_nodes(spec);

        EXPECT_EQ(nodes, (std::vector<Index>{2, 6, 10, 14, 18, 22}));
    }

    TEST(ProbeGeometry, PlaneRejectsPositionBeyondAxisExtent)
    {
        TestField field(4, 3, 2);
        auto macro = view_of(field, 4, 3, 2);

        PlaneSpec spec;
        spec.axis = 2;
        spec.pos = 2;
        EXPECT_THROW(ProbeGeometry::from_macro(macro).plane_nodes(spec), std::exception);
    }

    // ── Enstrophy ────────────────────────────────────────────────────────

    /// Solid-body rotation u = (-omega*y, omega*x) has vorticity 2*omega on every
    /// interior node, so the enstrophy is 0.5 * (2*omega)^2 * interior_count.
    TEST(Enstrophy, SolidBodyRotationMatchesVorticity)
    {
        constexpr Index N = 6;
        constexpr real_t omega = 0.5;
        TestField field(N, N, 1);
        for (Index y = 0; y < N; ++y)
        {
            for (Index x = 0; x < N; ++x)
            {
                field.ux[y * N + x] = -omega * static_cast<real_t>(y);
                field.uy[y * N + x] = omega * static_cast<real_t>(x);
            }
        }
        auto macro = view_of(field, N, N, 1);

        const real_t interior = static_cast<real_t>((N - 2) * (N - 2));
        EXPECT_NEAR(opencal::observers::enstrophy_of(macro), 0.5 * 4.0 * omega * omega * interior,
                    kTestToleranceWide);
    }

    TEST(Enstrophy, EveryInteriorLayerContributesInThreeDimensions)
    {
        constexpr Index N = 6;
        constexpr Index NZ = 4;
        constexpr real_t omega = 0.5;
        TestField field(N, N, NZ);
        for (Index z = 0; z < NZ; ++z)
        {
            for (Index y = 0; y < N; ++y)
            {
                for (Index x = 0; x < N; ++x)
                {
                    const Index idx = x + N * (y + N * z);
                    field.ux[idx] = -omega * static_cast<real_t>(y);
                    field.uy[idx] = omega * static_cast<real_t>(x);
                }
            }
        }
        auto macro = view_of(field, N, N, NZ);

        const real_t interior_xy = static_cast<real_t>((N - 2) * (N - 2));
        const real_t interior_z = static_cast<real_t>(NZ - 2);
        EXPECT_NEAR(opencal::observers::enstrophy_of(macro),
                    0.5 * 4.0 * omega * omega * interior_xy * interior_z, kTestToleranceWide);
    }

    // ── Strouhal 估计 ────────────────────────────────────────────────────

    TEST(ObserverStrouhal, EstimateRecoversKnownSheddingPeriod)
    {
        // 周期 400 步的正弦升力，参考长度 20、参考速度 0.05
        // → St = L/(U·T) = 20/(0.05·400) = 1.0
        std::vector<std::pair<Index, real_t>> samples;
        constexpr real_t TWO_PI = 6.28318530717958647692;
        for (Index step = 0; step <= 2400; step += 20)
            samples.emplace_back(step, std::sin(TWO_PI * static_cast<real_t>(step) / 400.0));

        const real_t st =
            opencal::observers::StrouhalNumber<opencal::core::lattice::D2Q9>::estimate(samples,
                                                                                       20.0, 0.05);
        EXPECT_NEAR(st, 1.0, 1e-3);
    }

    TEST(ObserverStrouhal, EstimateNeedsEnoughCrossings)
    {
        // 只有两个样本时不构成一个周期，估计量必须给 0 而不是乱猜
        std::vector<std::pair<Index, real_t>> samples{{0, 1.0}, {10, -1.0}};
        EXPECT_EQ(opencal::observers::StrouhalNumber<opencal::core::lattice::D2Q9>::estimate(
                      samples, 20.0, 0.05),
                  0.0);
    }

} // namespace
