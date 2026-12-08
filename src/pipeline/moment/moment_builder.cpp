// ============================================================================
//  moment_builder.cpp — compile-time construction of the moment engine
// ============================================================================
//
//  This file owns only the moment lowering: it binds the shared moment
//  storage to the HOME engine, applies the moment-specific boundaries, and
//  returns the scheme plus its observers.  Storage allocation, default and
//  explicit initial conditions live in the common compile phases.

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/boundaries/boundary_condition_registry.hpp>
#include <OpenCAL/boundaries/zone_boundary.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/moment/observer_registry.hpp>
#include <OpenCAL/observers/moment/sampling.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/preprocessing/cut_link_plan.hpp>
#include <OpenCAL/preprocessing/link_detector.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace opencal
{

namespace
{

/// Build the moment scheme for one concrete lattice.
template <class Lattice>
std::shared_ptr<core::IStepScheme> assemble_moment_scheme(
    const SimulationSpec &spec, cfg::View root, const IPhysicsModel &model,
    const preprocessing::PreprocessingResult &prep,
    SimulationAssembly &assembly, const std::string &output_dir,
    std::vector<std::shared_ptr<core::IObserver>> &observers)
{
    using Simulation =
        scheme::HOMEEngine<Lattice, core::real_t, core::real_t>;
    constexpr int dim = Lattice::D;

    const core::Index nx = spec.grid.Nx;
    const core::Index ny = spec.grid.Ny;
    const core::Index nz = spec.grid.Nz == 0 ? 1 : spec.grid.Nz;
    const core::Index nodes = nx * ny * nz;

    // Physics parameters come from the model; this builder only consumes them.
    const auto coefficients = model.transport(spec);
    ASSERT_ENSURE(coefficients.has_value(), ConfigValidationFailed,
                  "Physics.Re", "the model does not expose transport coefficients");
    const double nu = static_cast<double>(coefficients->nu);
    ASSERT_ENSURE(nu > 0.0 && coefficients->tau() < core::real_t(2),
                  ConfigValidationFailed, "Physics.Re/Physics.Nu",
                  "Moment relaxation rate is outside (0, 2)");

    const core::real_t omega = coefficients->omega();

    // The model must declare moment storage for this representation.  A model
    // written for distributions is rejected instead of silently ignored.
    ModelDefinition definition = model.definition();
    ASSERT_ENSURE(!definition.blocks.empty(), ConfigValidationFailed,
                  "ModelDefinition.blocks", "model declares no storage blocks");
    ASSERT_ENSURE(
        std::all_of(definition.blocks.begin(), definition.blocks.end(),
                    [](const BlockDefinition &block) {
                        return block.representation ==
                               core::RepresentationKind::Moment;
                    }),
        ConfigValidationFailed, "Physics.Representation",
        "model '" + std::string(model.name()) +
            "' does not support the Moment representation");

    // Wall geometry comes from the shared preprocessing stage.
    const std::vector<std::uint8_t> &solid = prep.solid;
    ASSERT_ENSURE(solid.size() == nodes, ConfigValidationFailed,
                  "PreprocessingResult.solid",
                  "solid mask and moment grid have different node counts");

    typename Simulation::grid_t grid;
    grid.nx = static_cast<int>(nx);
    grid.ny = static_cast<int>(ny);
    grid.nz = static_cast<int>(nz);

    grid.periodic = {spec.grid.per_x, spec.grid.per_y,
                     dim == 3 ? spec.grid.per_z : false};

    const std::vector<core::SurfaceData> links =
        preprocessing::build_cut_link_plan<Lattice>(prep, nx, ny, nz,
                                                    grid.periodic);

    ASSERT_ENSURE(assembly.nx == nx && assembly.ny == ny && assembly.nz == nz,
                  ConfigValidationFailed, "SimulationAssembly",
                  "common storage phase did not allocate the moment grid");

    auto *block = assembly.find(definition.blocks.front().name);
    ASSERT_ENSURE(block != nullptr, ConfigValidationFailed,
                  "ModelDefinition.blocks.name",
                  "state factory did not create the declared block");
    auto &moment_state =
        block->moment_state<dim, core::real_t, core::real_t>();

    auto simulation = std::make_unique<Simulation>(
        grid, solid, links, moment_state.shared_storage(), omega);
    Simulation *sim = simulation.get();
    switch (spec.execution.backend)
    {
    case Backend::CpuSerial:
        sim->set_backend(backend::BackendKind::CpuSerial);
        break;
    case Backend::CpuOmp:
        sim->set_backend(backend::BackendKind::CpuOmp);
        break;
    case Backend::Cuda:
        ASSERT_ENSURE(false, ConfigValidationFailed, "Execution.Backend",
                      "the Moment representation has no Cuda kernel; choose "
                      "CpuSerial or CpuOmp");
    }

    const int order = static_cast<int>(
        core::get_val_or<int64_t>(root, "Physics.ReconstructionOrder", 3));
    sim->kernel().set_reconstruction_order(order);

    const std::string dynamics =
        core::get_val_or<std::string>(root, "Physics.Dynamics", "BGK");
    if (dynamics != "BGK")
    {
        auto collision = dynamics::make_moment_collision<
            Lattice, core::real_t, core::real_t,
            opencal::dynamics::relaxation::NoSgs, false>(
            dynamics, omega, opencal::dynamics::relaxation::NoSgs{},
            core::span<const std::uint8_t>(solid.data(), solid.size()));
        if (collision)
            sim->kernel().set_collision(std::move(collision), dynamics);
        else
            OPENCAL_WARN("Moment: collision '", dynamics,
                         "' is not available for this lattice; using BGK");
    }

    const core::Vector<core::real_t, 3> body_force =
        core::get_vec_or<core::real_t, 3>(
            root, "Physics.BodyForce", core::Vector<core::real_t, 3>{});
    std::array<core::real_t, dim> body_force_dim{};
    for (int d = 0; d < dim; ++d)
        body_force_dim[d] = body_force[d];
    sim->set_body_force(body_force_dim);

    // Zone conditions other than walls (walls are carried by the cut links the
    // kernel walks).  The patch description and the name check are shared with
    // the distribution boundary path, so both representations agree on what a
    // zone means.
    for (std::size_t zi = 0; zi < prep.zones.size(); ++zi)
    {
        const auto &zd = prep.zones[zi];
        if (zd.boundary_kind.empty())
            continue;

        boundaries::validate_boundary_name(
            core::RepresentationKind::Moment, "Home", zd.boundary_kind);

        if (zd.boundary_kind == "BounceBack" || zd.boundary_kind == "MovingWall")
            continue; // handled by cut links / the wall stage

        const auto zone_nodes = prep.index_lists.get_nodes(zd.flag_type);
        if (zone_nodes.empty())
            continue;

        boundaries::moment::BoundarySpec bspec;
        static_cast<boundaries::BoundarySpec &>(bspec) =
            boundaries::make_boundary_spec(zd, zone_nodes, nx, ny, nz, dim,
                                           static_cast<std::int16_t>(zi));

        try
        {
            sim->add_boundary(zd.boundary_kind, bspec);
        }
        catch (const std::exception &error)
        {
            ASSERT_ENSURE(false, ConfigValidationFailed, "Zones.boundary",
                          std::string("zone '") + zd.name +
                              "' cannot be applied to the Moment representation: " +
                              error.what());
        }
    }

    // A representation without a convergence monitor still has to stop on a
    // non-finite state.  The policy is the same contract the run loop uses for
    // every representation.
    assembly.divergence_policy =
        std::make_shared<SimulationAssembly::CallbackDivergencePolicy>(
            [sim]() {
                auto view = sim->current_view();
                if (!std::isfinite(view.rho(0)))
                    return true;
                for (int d = 0; d < dim; ++d)
                    if (!std::isfinite(view.u(0, d)))
                        return true;
                return false;
            });

    // Model default: uniform rest.  Explicit InitialCondition entries are
    // projected afterwards into the shared moment storage.
    sim->initialize([&](int, int, int, auto view, core::Index idx) {
        view.set_rho(idx, 1.0);
        for (int d = 0; d < dim; ++d)
            view.set_u(idx, d, 0.0);
        for (int c = 0;
             c < opencal::representation::moment::MomentLayout<dim>::n_pi; ++c)
            view.set_pi(idx, c, 0.0);
    });

    initialization::apply_initial_conditions(assembly, spec, prep,
                                             prep.flag_field, definition);

    // Observation goes through the moment observer registry: the builder only
    // supplies sampling closures, never FFT or CSV code.
    for (const auto &obs : spec.execution.observers)
    {
        const core::Index interval = static_cast<core::Index>(
            core::get_val_or<int64_t>(obs.config, "interval",
                                      spec.execution.log_interval));
        const std::string path =
            output_dir + "/" +
            core::get_val_or<std::string>(obs.config, "output_path",
                                          obs.type + ".csv");

        observers::moment::MomentObserverArgs args;
        args.interval = interval;
        args.output_path = path;
        args.kinetic_energy = [sim, nodes, dim] {
            return observers::moment::kinetic_energy(*sim, nodes, dim);
        };
        args.write_spectrum = [sim, nx, ny, nz, dim](std::ostream &out,
                                                    core::Index step) {
            observers::moment::write_spectrum(sim->current_view(), nx, ny, nz,
                                             dim, step, out);
        };

        auto observer =
            observers::moment::moment_observer_registry().try_create(obs.type,
                                                                     args);
        if (observer)
            observers.push_back(std::move(observer));
        else
            OPENCAL_WARN("Moment: observer '", obs.type,
                         "' is not available for this representation");
    }

    OPENCAL_INFO("Moment engine: ", static_cast<long long>(nx), "x",
                 static_cast<long long>(ny), "x", static_cast<long long>(nz),
                 " lattice=", Lattice::Q, " order=", order,
                 " collision=", sim->kernel().collision_name(),
                 " omega=", omega, " periodic=", grid.periodic[0],
                 grid.periodic[1], grid.periodic[2],
                 " solid=", static_cast<long long>(
                                std::count(solid.begin(), solid.end(),
                                           std::uint8_t{1})),
                 " links=", static_cast<long long>(links.size()));

    return std::make_shared<
        scheme::MomentScheme<Lattice, core::real_t, core::real_t>>(
        std::move(simulation));
}

} // namespace

namespace pipeline
{

SchemeBuildResult build_moment_scheme(SchemeBuildContext &ctx)
{
    ctx.assembly.capabilities = {core::RepresentationKind::Moment, false,
                                 false};
    const SimulationSpec &spec = ctx.spec;
    cfg::View root = ctx.root;
    const IPhysicsModel &model = ctx.model;
    const preprocessing::PreprocessingResult &prep = ctx.prep;
    SimulationAssembly &assembly = ctx.assembly;
    const std::string &output_dir = ctx.output_dir;

    SchemeBuildResult build;

    const int dim = spec.grid.Nz <= 1 ? 2 : 3;
    LatticeTag tag = dim == 2 ? LatticeTag::D2Q9 : LatticeTag::D3Q27;

    const std::string requested =
        core::get_val_or<std::string>(root, "Physics.Lattice", "");
    if (!requested.empty())
    {
        if (requested == "D2Q9")
            tag = LatticeTag::D2Q9;
        else if (requested == "D3Q19")
            tag = LatticeTag::D3Q19;
        else if (requested == "D3Q27")
            tag = LatticeTag::D3Q27;
        else
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Lattice",
                          "Moment supports D2Q9/D3Q19/D3Q27, got '" +
                              requested + "'");
        ASSERT_ENSURE(lattice_d(tag) == dim, ConfigValidationFailed,
                      "Physics.Lattice",
                      "lattice dimension does not match the grid");
    }

    switch (tag)
    {
    case LatticeTag::D2Q9:
        build.scheme = assemble_moment_scheme<core::lattice::D2Q9>(
            spec, root, model, prep, assembly, output_dir, build.observers);
        break;
    case LatticeTag::D3Q19:
        build.scheme = assemble_moment_scheme<core::lattice::D3Q19>(
            spec, root, model, prep, assembly, output_dir, build.observers);
        break;
    case LatticeTag::D3Q27:
        build.scheme = assemble_moment_scheme<core::lattice::D3Q27>(
            spec, root, model, prep, assembly, output_dir, build.observers);
        break;
    default:
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Lattice",
                      "unsupported lattice for the Moment representation");
    }
    return build;
}

} // namespace pipeline

} // namespace opencal
