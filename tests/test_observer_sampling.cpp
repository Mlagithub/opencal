#include <gtest/gtest.h>

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/enstrophy.hpp>
#include <OpenCAL/observers/probe_geometry.hpp>

#include <cmath>
#include <vector>

namespace {

using opencal::core::Index;
using opencal::core::real_t;
using opencal::domain::AnyFieldView;
using opencal::domain::MacroFieldView;
using opencal::observers::build_line_nodes;
using opencal::observers::build_plane_nodes;
using opencal::observers::LineSpec;
using opencal::observers::PlaneSpec;

/// Analytic macroscopic field over a nx*ny*nz grid, filled by a callback.
struct TestField {
    std::vector<real_t> rho, ux, uy, uz;

    TestField(Index nx, Index ny, Index nz) : rho(nx * ny * nz, 1.0),
                                              ux(nx * ny * nz, 0.0),
                                              uy(nx * ny * nz, 0.0),
                                              uz(nx * ny * nz, 0.0) {}

    Index num_nodes() const { return rho.size(); }
    static int num_components() { return 4; }

    const real_t* component_data(int c) const {
        switch (c) {
        case 0: return rho.data();
        case 1: return ux.data();
        case 2: return uy.data();
        default: return uz.data();
        }
    }

    static const char* component_name(int c) {
        static const char* names[] = {"rho", "ux", "uy", "uz"};
        return names[c];
    }

    static int num_vec_groups() { return 1; }

    opencal::domain::VecGroupInfo vec_group(int) const {
        return opencal::domain::VecGroupInfo{"Velocity", 1, 2, 3};
    }
};

MacroFieldView view_of(TestField& field, Index nx, Index ny, Index nz) {
    return MacroFieldView(AnyFieldView(field), nx, ny, nz);
}

// ── Line geometry ────────────────────────────────────────────────────

TEST(ProbeGeometry, LineAlongYKeepsTransverseAxisIndex) {
    TestField field(4, 3, 1);
    auto macro = view_of(field, 4, 3, 1);

    LineSpec spec;
    spec.axis = 1;
    spec.x = 2;
    const auto nodes = build_line_nodes(macro, spec);

    EXPECT_EQ(nodes, (std::vector<Index>{2, 6, 10}));
}

TEST(ProbeGeometry, LineRangeClipsToRequestedSegment) {
    TestField field(4, 3, 1);
    auto macro = view_of(field, 4, 3, 1);

    LineSpec spec;
    spec.axis = 0;
    spec.y = 1;
    spec.start = 1;
    spec.end = 2;
    const auto nodes = build_line_nodes(macro, spec);

    EXPECT_EQ(nodes, (std::vector<Index>{5, 6}));
}

TEST(ProbeGeometry, LineRejectsOutOfRangeTransverseIndex) {
    TestField field(4, 3, 1);
    auto macro = view_of(field, 4, 3, 1);

    LineSpec spec;
    spec.axis = 1;
    spec.x = 4;
    EXPECT_THROW(build_line_nodes(macro, spec), std::exception);
}

TEST(ProbeGeometry, LineRejectsRangeBeyondAxisExtent) {
    TestField field(4, 3, 1);
    auto macro = view_of(field, 4, 3, 1);

    LineSpec spec;
    spec.axis = 1;
    spec.start = 0;
    spec.end = 3;
    EXPECT_THROW(build_line_nodes(macro, spec), std::exception);
}

// ── Plane geometry ───────────────────────────────────────────────────

TEST(ProbeGeometry, PlanePerpendicularToZIsContiguousSlab) {
    TestField field(4, 3, 2);
    auto macro = view_of(field, 4, 3, 2);

    PlaneSpec spec;
    spec.axis = 2;
    spec.pos = 1;
    const auto nodes = build_plane_nodes(macro, spec);

    EXPECT_EQ(nodes.size(), 12u);
    EXPECT_EQ(nodes.front(), 12u);
    EXPECT_EQ(nodes.back(), 23u);
}

TEST(ProbeGeometry, PlanePerpendicularToXSelectsOneColumnPerLayer) {
    TestField field(4, 3, 2);
    auto macro = view_of(field, 4, 3, 2);

    PlaneSpec spec;
    spec.axis = 0;
    spec.pos = 2;
    const auto nodes = build_plane_nodes(macro, spec);

    EXPECT_EQ(nodes, (std::vector<Index>{2, 6, 10, 14, 18, 22}));
}

TEST(ProbeGeometry, PlaneRejectsPositionBeyondAxisExtent) {
    TestField field(4, 3, 2);
    auto macro = view_of(field, 4, 3, 2);

    PlaneSpec spec;
    spec.axis = 2;
    spec.pos = 2;
    EXPECT_THROW(build_plane_nodes(macro, spec), std::exception);
}

// ── Enstrophy ────────────────────────────────────────────────────────

/// Solid-body rotation u = (-omega*y, omega*x) has vorticity 2*omega on every
/// interior node, so the enstrophy is 0.5 * (2*omega)^2 * interior_count.
TEST(Enstrophy, SolidBodyRotationMatchesVorticity) {
    constexpr Index N = 6;
    constexpr real_t omega = 0.5;
    TestField field(N, N, 1);
    for (Index y = 0; y < N; ++y) {
        for (Index x = 0; x < N; ++x) {
            field.ux[y * N + x] = -omega * static_cast<real_t>(y);
            field.uy[y * N + x] = omega * static_cast<real_t>(x);
        }
    }
    auto macro = view_of(field, N, N, 1);

    const real_t interior = static_cast<real_t>((N - 2) * (N - 2));
    EXPECT_NEAR(opencal::observers::enstrophy_of(macro),
                0.5 * 4.0 * omega * omega * interior, 1e-9);
}

TEST(Enstrophy, EveryInteriorLayerContributesInThreeDimensions) {
    constexpr Index N = 6;
    constexpr Index NZ = 4;
    constexpr real_t omega = 0.5;
    TestField field(N, N, NZ);
    for (Index z = 0; z < NZ; ++z) {
        for (Index y = 0; y < N; ++y) {
            for (Index x = 0; x < N; ++x) {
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
                0.5 * 4.0 * omega * omega * interior_xy * interior_z, 1e-9);
}

} // namespace
