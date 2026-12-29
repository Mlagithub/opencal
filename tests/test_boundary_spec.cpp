// ============================================================================
//  test_boundary_spec.cpp — shared boundary descriptor and projection checks
// ============================================================================
//
//  The zone parser builds one representation-independent BoundarySpec; each
//  representation projects that spec through its own condition table.  These
//  cases pin the capability matrix, verify the parsed fields, and compare the
//  spec-driven distribution projection bit for bit against the direct
//  constructors that define the existing boundary behaviour.

#include <OpenCAL/boundaries/boundary_capabilities.hpp>
#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/moment/boundaries.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_projector.hpp>
#include <OpenCAL/boundaries/zone_boundary.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define OPENCAL_BOUNDARY_SPEC_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_BOUNDARY_SPEC_GETPID getpid
#endif

namespace
{

    namespace core = opencal::core;
    namespace domain = opencal::domain;
    namespace boundaries = opencal::boundaries;
    namespace preprocessing = opencal::preprocessing;

    using Lattice = core::lattice::D2Q9;
    using core::Index;
    using core::real_t;

    constexpr Index kNx = 4;
    constexpr Index kNy = 4;
    constexpr Index kN = kNx * kNy;

    core::Vector<real_t, 3> to_vector(const std::array<real_t, 3> &values)
    {
        return core::Vector<real_t, 3>{values[0], values[1], values[2]};
    }

    struct PdfGrid
    {
        std::vector<real_t> pdfs;
        std::vector<real_t> rho;
        std::vector<real_t> ux;
        std::vector<real_t> uy;
        std::vector<real_t> uz;
        domain::FlagField flags{kN};

        PdfGrid() : pdfs(static_cast<std::size_t>(Lattice::Q) * kN), rho(kN), ux(kN), uy(kN), uz(kN)
        {
            for (Index idx = 0; idx < kN; ++idx)
            {
                rho[idx] = real_t(1) + real_t(0.01) * static_cast<real_t>(idx);
                ux[idx] = real_t(0.02) + real_t(0.001) * static_cast<real_t>(idx);
                uy[idx] = real_t(-0.01) + real_t(0.002) * static_cast<real_t>(idx);
                uz[idx] = real_t(0);
                for (int q = 0; q < Lattice::Q; ++q)
                    pdfs[static_cast<std::size_t>(q) * kN + idx] =
                        real_t(0.03) * static_cast<real_t>(idx + 1) +
                        real_t(0.001) * static_cast<real_t>(q);
            }
            for (Index x = 0; x < kNx; ++x)
                for (Index y = 0; y < kNy; ++y)
                    flags.set_flag(y * kNx + x, opencal::NodeFlag::FLUID);
        }

        opencal::representation::pdf::PdfView<Lattice> view()
        {
            return opencal::representation::pdf::PdfView<Lattice>(pdfs.data(), kN, kNx, kNy, 1,
                                                                  false, false, false);
        }

        opencal::representation::pdf::MacroView macro()
        {
            return opencal::representation::pdf::MacroView(
                rho.data(), ux.data(), uy.data(), uz.data(), kN, kNx, kNy, 1, false, false, false);
        }
    };

    std::vector<Index> boundary_nodes()
    {
        std::vector<Index> nodes;
        for (Index y = 0; y < kNy; ++y)
            nodes.push_back(y * kNx);
        return nodes;
    }

    preprocessing::ZoneDescriptor make_zone(const char *boundary_kind)
    {
        preprocessing::ZoneDescriptor zone;
        zone.name = "test_zone";
        zone.boundary_kind = boundary_kind;
        zone.velocity = {real_t(0.05), real_t(-0.02), real_t(0)};
        zone.density = real_t(1.02);
        zone.wall_axis = 0;
        zone.wall_dir = 1;
        return zone;
    }

    void expect_same_pdf_grid(const PdfGrid &lhs, const PdfGrid &rhs)
    {
        ASSERT_EQ(lhs.pdfs.size(), rhs.pdfs.size());
        for (std::size_t i = 0; i < lhs.pdfs.size(); ++i)
            EXPECT_EQ(lhs.pdfs[i], rhs.pdfs[i]) << "pdf index " << i;
        for (Index idx = 0; idx < kN; ++idx)
        {
            EXPECT_EQ(lhs.rho[idx], rhs.rho[idx]) << "rho node " << idx;
            EXPECT_EQ(lhs.ux[idx], rhs.ux[idx]) << "ux node " << idx;
            EXPECT_EQ(lhs.uy[idx], rhs.uy[idx]) << "uy node " << idx;
        }
    }

    std::string capability_config(const std::string &representation, const std::string &boundary)
    {
        std::string yaml = R"YAML(
Domain:
  Resolution: 8
  Periodic: ["y"]

Physics:
  Model: "IsothermalFlow"
  Representation: "@@REPRESENTATION@@"
  Lattice: "D2Q9"
  Dynamics: "BGK"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05

Execution:
  MaxSteps: 1
  Backend: "CpuSerial"
  Convergence:
    Enabled: false

Zones:
  - name: "target"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [0.0, 0.875, 0.0] }
    boundary: "@@BOUNDARY@@"
    wall_axis: 0
    wall_dir: 1
)YAML";
        const auto replace_all =
            [](std::string &text, const std::string &from, const std::string &to)
        {
            std::size_t pos = 0;
            while ((pos = text.find(from, pos)) != std::string::npos)
            {
                text.replace(pos, from.size(), to);
                pos += to.size();
            }
        };
        replace_all(yaml, "@@REPRESENTATION@@", representation);
        replace_all(yaml, "@@BOUNDARY@@", boundary);
        return yaml;
    }

    std::string try_init_error(const std::string &yaml, const std::string &tag)
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto dir =
            std::filesystem::temp_directory_path() /
            ("opencal_boundary_spec_" + tag + "_" + std::to_string(OPENCAL_BOUNDARY_SPEC_GETPID()) +
             "_" + std::to_string(stamp));
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        const auto config_path = dir / "case.yaml";
        {
            std::ofstream out(config_path, std::ios::binary | std::ios::trunc);
            out << yaml;
        }
        std::string error;
        try
        {
            paramweave::Parameter params;
            params.load(config_path.string());
            auto sim = opencal::Simulation::init(params.view(), "boundary_spec_" + tag,
                                                 (dir / "out").string());
            (void)sim;
        }
        catch (const std::exception &exception)
        {
            error = exception.what();
        }
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        return error;
    }

} // namespace

TEST(BoundaryCapability, ListsEveryKindAndRejectsUnsupportedCombinations)
{
    const std::array<opencal::BoundaryKind, 10> kinds{
        opencal::BoundaryKind::VelocityInlet,      opencal::BoundaryKind::NeeVelocityInlet,
        opencal::BoundaryKind::ZeroGradientOutlet, opencal::BoundaryKind::ConvectiveOutlet,
        opencal::BoundaryKind::PressureOutlet,     opencal::BoundaryKind::Symmetry,
        opencal::BoundaryKind::Periodic,           opencal::BoundaryKind::BounceBack,
        opencal::BoundaryKind::MovingWall,         opencal::BoundaryKind::CurvedWall,
    };
    for (const opencal::BoundaryKind kind : kinds)
    {
        EXPECT_NE(boundaries::find_boundary_capability(kind), nullptr);
        EXPECT_STRNE(boundaries::boundary_kind_name(kind), "Unknown");
    }

    using opencal::BackendKind;
    using opencal::BoundaryKind;
    using opencal::RepresentationKind;
    const auto rejects =
        [](RepresentationKind representation, BoundaryKind kind, BackendKind backend)
    {
        EXPECT_FALSE(boundaries::boundary_supported(representation, kind, backend));
        const std::string error =
            boundaries::boundary_capability_error(representation, kind, backend);
        EXPECT_FALSE(error.empty());
        EXPECT_NE(error.find(boundaries::boundary_kind_name(kind)), std::string::npos) << error;
        return error;
    };
    const auto accepts =
        [](RepresentationKind representation, BoundaryKind kind, BackendKind backend)
    {
        EXPECT_TRUE(boundaries::boundary_supported(representation, kind, backend));
        EXPECT_TRUE(boundaries::boundary_capability_error(representation, kind, backend).empty());
    };

    for (const BoundaryKind kind :
         {BoundaryKind::VelocityInlet, BoundaryKind::ZeroGradientOutlet,
          BoundaryKind::ConvectiveOutlet, BoundaryKind::PressureOutlet, BoundaryKind::BounceBack,
          BoundaryKind::MovingWall, BoundaryKind::CurvedWall})
    {
        accepts(RepresentationKind::Pdf, kind, BackendKind::CpuSerial);
    }
    for (const BoundaryKind kind :
         {BoundaryKind::VelocityInlet, BoundaryKind::NeeVelocityInlet,
          BoundaryKind::ZeroGradientOutlet, BoundaryKind::ConvectiveOutlet,
          BoundaryKind::PressureOutlet, BoundaryKind::BounceBack, BoundaryKind::MovingWall})
    {
        accepts(RepresentationKind::Pdf, kind, BackendKind::Cuda);
    }
    rejects(RepresentationKind::Pdf, BoundaryKind::CurvedWall, BackendKind::Cuda);
    rejects(RepresentationKind::Pdf, BoundaryKind::Symmetry, BackendKind::CpuSerial);
    rejects(RepresentationKind::Pdf, BoundaryKind::Periodic, BackendKind::CpuSerial);

    for (const BoundaryKind kind :
         {BoundaryKind::VelocityInlet, BoundaryKind::ZeroGradientOutlet,
          BoundaryKind::ConvectiveOutlet, BoundaryKind::PressureOutlet, BoundaryKind::BounceBack,
          BoundaryKind::MovingWall, BoundaryKind::CurvedWall})
    {
        accepts(RepresentationKind::Moment, kind, BackendKind::CpuSerial);
        accepts(RepresentationKind::Moment, kind, BackendKind::Cuda);
    }
    accepts(RepresentationKind::Moment, BoundaryKind::Symmetry, BackendKind::CpuSerial);
    accepts(RepresentationKind::Moment, BoundaryKind::Periodic, BackendKind::CpuSerial);
    rejects(RepresentationKind::Moment, BoundaryKind::NeeVelocityInlet, BackendKind::CpuSerial);
    rejects(RepresentationKind::Moment, BoundaryKind::Symmetry, BackendKind::Cuda);
    rejects(RepresentationKind::Moment, BoundaryKind::Periodic, BackendKind::Cuda);
}

TEST(BoundaryCapability, BuildersRejectUnsupportedRepresentations)
{
    if (opencal::communication::MpiGuard::instance().enabled())
        GTEST_SKIP() << "the configuration cases run a single-rank simulation";

    const std::string pdf_symmetry =
        try_init_error(capability_config("Pdf", "Symmetry"), "pdf_symmetry");
    EXPECT_NE(pdf_symmetry.find("Symmetry"), std::string::npos) << pdf_symmetry;
    EXPECT_NE(pdf_symmetry.find("Pdf"), std::string::npos) << pdf_symmetry;

    const std::string moment_nee =
        try_init_error(capability_config("Moment", "VelocityInlet_NEE"), "moment_nee");
    EXPECT_NE(moment_nee.find("VelocityInlet_NEE"), std::string::npos) << moment_nee;
    EXPECT_NE(moment_nee.find("Moment"), std::string::npos) << moment_nee;
}

TEST(BoundarySpec, ParsesZoneIntoSharedDescriptorAndAttachesPatch)
{
    preprocessing::ZoneDescriptor zone = make_zone("VelocityInlet");
    zone.profile.kind = "parabolic";
    zone.profile.axis = 1;
    zone.profile.ramp_steps = 5;

    const std::vector<Index> nodes = boundary_nodes();
    const core::span<const Index> span(nodes.data(), nodes.size());
    const boundaries::BoundarySpec base = boundaries::make_boundary_spec_base(zone, 3);
    EXPECT_EQ(base.kind, opencal::BoundaryKind::VelocityInlet);
    EXPECT_EQ(base.zone_id, 3);
    EXPECT_EQ(base.velocity[0], zone.velocity[0]);
    EXPECT_EQ(base.rho, zone.density);
    EXPECT_EQ(base.axis, zone.wall_axis);
    EXPECT_EQ(base.wall_dir, zone.wall_dir);
    EXPECT_EQ(base.ramp_steps, 5);
    EXPECT_EQ(base.inlet_profile, "parabolic");
    EXPECT_EQ(base.profile_axis, 1);
    EXPECT_EQ(base.direction(), core::FaceDirection::XPos);

    boundaries::BoundarySpec spec = base;
    boundaries::attach_boundary_patch(spec, span, kNx, kNy, 1, 2);
    EXPECT_EQ(spec.patch.size(), nodes.size());
    EXPECT_EQ(spec.node_velocity.size(), nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        EXPECT_EQ(spec.patch[i].node, nodes[i]);
        EXPECT_TRUE(spec.patch[i].has_donor);
        EXPECT_EQ(spec.patch[i].donor, nodes[i] + 1);
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(spec.velocity_at(i)[d], spec.node_velocity[i][static_cast<std::size_t>(d)]);
    }
    EXPECT_GT(spec.node_velocity[1][0], spec.node_velocity[0][0]);

    const boundaries::BoundarySpec combined =
        boundaries::make_boundary_spec(zone, span, kNx, kNy, 1, 2, 3);
    EXPECT_EQ(combined.kind, spec.kind);
    EXPECT_EQ(combined.patch.size(), spec.patch.size());
    ASSERT_EQ(combined.node_velocity.size(), spec.node_velocity.size());
    for (std::size_t i = 0; i < combined.node_velocity.size(); ++i)
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(combined.node_velocity[i][static_cast<std::size_t>(d)],
                      spec.node_velocity[i][static_cast<std::size_t>(d)]);
}

TEST(BoundarySpec, PdfProjectorMatchesDirectConditionsBitwise)
{
    const std::vector<Index> nodes = boundary_nodes();
    const core::span<const Index> span(nodes.data(), nodes.size());

    const auto run = [&](const char *kind_name, const std::string &label)
    {
        SCOPED_TRACE(label);
        preprocessing::ZoneDescriptor zone = make_zone(kind_name);
        const boundaries::BoundarySpec spec =
            boundaries::make_boundary_spec(zone, span, kNx, kNy, 1, 2, 0);
        ASSERT_EQ(spec.kind, boundaries::parse_boundary_kind(kind_name));
        const boundaries::BoundaryConstraint constraint =
            boundaries::make_boundary_constraint(spec);

        PdfGrid projected_grid;
        PdfGrid reference_grid;
        for (Index idx = 0; idx < kN; ++idx)
        {
            projected_grid.flags.set_flag(idx, opencal::NodeFlag::FLUID);
            reference_grid.flags.set_flag(idx, opencal::NodeFlag::FLUID);
        }

        auto projected_view = projected_grid.view();
        auto projected_macro = projected_grid.macro();
        auto reference_view = reference_grid.view();
        auto reference_macro = reference_grid.macro();

        boundaries::pdf::PdfBoundaryCondition<Lattice> condition(
            constraint, opencal::representation::pdf::PdfStateLayer<Lattice>(projected_view),
            projected_macro, projected_grid.flags, kNx, kNy, 1);
        const core::BoundaryContext context{0, 0};
        condition.apply(opencal::StepStage::ApplyBoundary, context);

        boundaries::pdf::PdfBoundaryContext<Lattice> direct_ctx{
            opencal::representation::pdf::PdfStateLayer<Lattice>(reference_view),
            reference_macro,
            reference_grid.flags,
            kNx,
            kNy,
            1,
            0,
            0,
            nullptr};
        boundaries::pdf::project_pdf_boundary(constraint, direct_ctx);
        expect_same_pdf_grid(projected_grid, reference_grid);
    };

    run("BounceBack", "BounceBack");
    run("MovingWall", "MovingWall");
    run("VelocityInlet", "VelocityInlet");
    run("VelocityInlet_NEE", "NeeVelocityInlet");
    run("ZeroGradientOutlet", "ZeroGradientOutlet");
    run("ConvectiveOutlet", "ConvectiveOutlet");
    run("PressureOutlet", "PressureOutlet");
}

TEST(BoundarySpec, ConstraintCachesNodesAndValidatesPressureDensity)
{
    const std::vector<Index> nodes = boundary_nodes();
    const core::span<const Index> span(nodes.data(), nodes.size());

    {
        preprocessing::ZoneDescriptor zone = make_zone("BounceBack");
        const boundaries::BoundarySpec spec =
            boundaries::make_boundary_spec(zone, span, kNx, kNy, 1, 2, 0);
        const boundaries::BoundaryConstraint constraint =
            boundaries::make_boundary_constraint(spec);
        ASSERT_EQ(constraint.nodes.size(), spec.patch.size());
        for (std::size_t i = 0; i < spec.patch.size(); ++i)
            EXPECT_EQ(constraint.nodes[i], spec.patch[i].node);
    }

    // Prescribed pressure needs a positive density target; the check is a
    // zone-level field check so every rank reaches the same verdict.
    {
        preprocessing::ZoneDescriptor zone = make_zone("PressureOutlet");
        zone.density = real_t(0);
        const boundaries::BoundarySpec spec =
            boundaries::make_boundary_spec(zone, span, kNx, kNy, 1, 2, 0);
        EXPECT_THROW(boundaries::validate_boundary_constraint_spec(spec), std::invalid_argument);
        EXPECT_THROW(boundaries::make_boundary_constraint(spec), std::invalid_argument);
    }

    // Other kinds do not read the density field.
    {
        preprocessing::ZoneDescriptor zone = make_zone("VelocityInlet");
        zone.density = real_t(0);
        const boundaries::BoundarySpec spec =
            boundaries::make_boundary_spec(zone, span, kNx, kNy, 1, 2, 0);
        EXPECT_NO_THROW(boundaries::validate_boundary_constraint_spec(spec));
    }
}

TEST(BoundarySpec, PdfInletProfileAndRampUseSpecNodeVelocity)
{
    const std::vector<Index> nodes = boundary_nodes();
    const core::span<const Index> span(nodes.data(), nodes.size());
    preprocessing::ZoneDescriptor zone = make_zone("VelocityInlet");
    zone.profile.kind = "parabolic";
    zone.profile.axis = 1;
    zone.profile.ramp_steps = 4;
    const boundaries::BoundarySpec spec =
        boundaries::make_boundary_spec(zone, span, kNx, kNy, 1, 2, 0);
    ASSERT_EQ(spec.node_velocity.size(), nodes.size());
    const boundaries::BoundaryConstraint constraint = boundaries::make_boundary_constraint(spec);

    PdfGrid grid;
    for (Index idx = 0; idx < kN; ++idx)
        grid.flags.set_flag(idx, opencal::NodeFlag::FLUID);
    auto view = grid.view();
    auto macro = grid.macro();
    boundaries::pdf::PdfBoundaryContext<Lattice> ctx{
        opencal::representation::pdf::PdfStateLayer<Lattice>(view),
        macro,
        grid.flags,
        kNx,
        kNy,
        1,
        0,
        2,
        nullptr};
    boundaries::pdf::project_pdf_boundary(constraint, ctx);

    const Index step = 2;
    const real_t ramp = real_t(0.5) * (real_t(1) - std::cos(real_t(3.14159265358979323846) *
                                                            static_cast<real_t>(step) / real_t(4)));
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        const Index node = nodes[i];
        EXPECT_NEAR(grid.ux[node], spec.node_velocity[i][0] * ramp, 1e-12);
        EXPECT_NEAR(grid.uy[node], spec.node_velocity[i][1] * ramp, 1e-12);
    }
}

TEST(BoundarySpec, ZoneParsedSpecDrivesMomentProjectors)
{
    using Storage = opencal::representation::moment::MomentStorage<2, real_t, real_t>;
    using View = opencal::representation::moment::MomentView<2, real_t, real_t>;
    using Context = boundaries::moment::BoundaryContext<2, real_t, real_t>;

    const std::vector<Index> nodes = boundary_nodes();
    const core::span<const Index> span(nodes.data(), nodes.size());

    const auto run = [&](const char *kind_name)
    {
        SCOPED_TRACE(kind_name);
        preprocessing::ZoneDescriptor zone = make_zone(kind_name);
        zone.profile.kind = "parabolic";
        zone.profile.axis = 1;
        zone.profile.ramp_steps = 4;
        const boundaries::BoundarySpec spec =
            boundaries::make_boundary_spec(zone, span, kNx, kNy, 1, 2, 1);
        const boundaries::BoundaryConstraint constraint =
            boundaries::make_boundary_constraint(spec);
        EXPECT_EQ(constraint.kind,
                  boundaries::boundary_constraint_kind(boundaries::parse_boundary_kind(kind_name)));
        EXPECT_STREQ(boundaries::boundary_kind_name(constraint.spec.kind),
                     boundaries::boundary_kind_name(boundaries::parse_boundary_kind(kind_name)));
        Storage storage(kN);
        Context context{View(storage.current()), View(storage.next()), real_t(1), real_t(1.9), 0};
        boundaries::moment::project_moment_boundary(constraint, context,
                                                    opencal::StepStage::ApplyBoundary);
    };

    run("VelocityInlet");
    run("ZeroGradientOutlet");
    run("ConvectiveOutlet");
    run("PressureOutlet");
    run("Symmetry");
    run("Periodic");
    run("BounceBack");
    run("MovingWall");

    preprocessing::ZoneDescriptor wall_zone = make_zone("MovingWall");
    const boundaries::BoundarySpec wall_spec =
        boundaries::make_boundary_spec(wall_zone, span, kNx, kNy, 1, 2, 1);
    const boundaries::BoundaryConstraint wall_constraint =
        boundaries::make_boundary_constraint(wall_spec);
    EXPECT_EQ(wall_constraint.kind, boundaries::BoundaryConstraintKind::MovingNoSlip);
    EXPECT_EQ(wall_constraint.spec.zone_id, 1);
    EXPECT_EQ(wall_constraint.spec.velocity[0], wall_spec.velocity[0]);
    EXPECT_EQ(wall_constraint.spec.velocity[1], wall_spec.velocity[1]);

    // The parsed spec carries the prescribed state into the moment projection.
    preprocessing::ZoneDescriptor inlet_zone = make_zone("VelocityInlet");
    const boundaries::BoundarySpec inlet_spec =
        boundaries::make_boundary_spec(inlet_zone, span, kNx, kNy, 1, 2, 1);
    const boundaries::BoundaryConstraint inlet_constraint =
        boundaries::make_boundary_constraint(inlet_spec);
    Storage storage(kN);
    View current(storage.current());
    View next(storage.next());
    for (Index n = 0; n < kN; ++n)
    {
        current.set_rho(n, 2);
        current.set_u(n, 0, 0.1);
        current.set_u(n, 1, 0.2);
        for (int c = 0; c < 3; ++c)
            current.set_pi(n, c, 0.3);
    }
    Context context{current, next, real_t(1), real_t(1.9), 0};
    boundaries::moment::project_moment_boundary(inlet_constraint, context,
                                                opencal::StepStage::ApplyBoundary);
    for (const Index node : nodes)
    {
        EXPECT_EQ(next.rho(node), inlet_spec.rho);
        EXPECT_EQ(next.u(node, 0), inlet_spec.velocity[0]);
        EXPECT_EQ(next.u(node, 1), inlet_spec.velocity[1]);
        for (int c = 0; c < 3; ++c)
            EXPECT_EQ(next.pi(node, c), real_t(0));
    }
}
