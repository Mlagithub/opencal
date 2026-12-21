// ============================================================================
//  moment_builder.cpp — compile-time construction of the moment engine
// ============================================================================
//
//  This file owns only the moment lowering: it binds the shared moment
//  storage to the HOME engine, applies the moment-specific boundaries, and
//  appends its observers to the run's Observation collection.  Storage allocation,
//  default and explicit initial conditions live in the common compile phases.

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/boundaries/zone_boundary.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/moment_observation_services.hpp>
#include <OpenCAL/observers/sampling.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include "../convergence_builder.hpp"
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
    const Config &spec, cfg::View root, const IPhysicsModel &model,
    const preprocessing::PreprocessingResult &prep,
    SimulationAssembly &assembly, const std::string &output_dir,
    pipeline::Observation &observations)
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
                  ConfigValidationFailed, "Physics.Re",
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
                               RepresentationKind::Moment;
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

    ASSERT_ENSURE(assembly.block().nx == nx && assembly.block().ny == ny &&
                      assembly.block().nz == nz,
                  ConfigValidationFailed, "SimulationAssembly",
                  "common storage phase did not allocate the moment grid");

    auto *block = assembly.find(definition.blocks.front().name);
    ASSERT_ENSURE(block != nullptr, ConfigValidationFailed,
                  "ModelDefinition.blocks.name",
                  "state factory did not create the declared block");
    auto &moment_state =
        block->moment_state<dim, core::real_t, core::real_t>();

    // Reject unsupported Dynamics/Sgs/backend combinations before the engine
    // is built, so an invalid case never reaches storage or the step loop.
    const std::string dynamics =
        core::get_val_or<std::string>(root, "Physics.Dynamics", "BGK");
    const std::string sgs =
        core::get_val_or<std::string>(root, "Physics.Sgs", "None");
    const core::Vector<core::real_t, 3> body_force =
        core::get_vec_or<core::real_t, 3>(
            root, "Physics.BodyForce", core::Vector<core::real_t, 3>{});
    bool has_body_force = false;
    for (int d = 0; d < dim; ++d)
        has_body_force = has_body_force || body_force[d] != core::real_t(0);
    dynamics::validate_physics(RepresentationKind::Moment,
                               lattice_tag_of<Lattice>, dynamics, sgs,
                               spec.backend, has_body_force);

    auto simulation = std::make_unique<Simulation>(
        grid, solid, links, moment_state.shared_storage(), omega);
    Simulation *sim = simulation.get();
    switch (spec.backend)
    {
    case BackendKind::CpuSerial:
        sim->set_backend(BackendKind::CpuSerial);
        break;
    case BackendKind::CpuOmp:
        sim->set_backend(BackendKind::CpuOmp);
        break;
    case BackendKind::Cuda:
        // 设备引擎在内核参数（阶数、碰撞、外力）都设好之后再挂，见下方。
        break;
    }

    const int order = static_cast<int>(
        core::get_val_or<int64_t>(root, "Physics.ReconstructionOrder", 3));
    sim->kernel().set_reconstruction_order(order);

    if (dynamics != "BGK")
    {
        auto collision = dynamics::make_moment_collision<
            Lattice, core::real_t, core::real_t,
            opencal::dynamics::relaxation::NoSgs, false>(
            dynamics, omega, opencal::dynamics::relaxation::NoSgs{},
            core::span<const std::uint8_t>(solid.data(), solid.size()));
        sim->kernel().set_collision(std::move(collision), dynamics);
    }

    std::array<core::real_t, dim> body_force_dim{};
    for (int d = 0; d < dim; ++d)
        body_force_dim[d] = body_force[d];
    sim->set_body_force(body_force_dim);

    // 设备后端在阶数、碰撞规则、外力都确定之后挂载；固体、cut link 与
    // 入口/出口面条件都由设备内核处理，其余边界组合在下面逐 zone 拒绝。
    if (spec.backend == BackendKind::Cuda)
    {
        std::string gpu_error;
        if (!sim->enable_gpu(gpu_error))
        {
            ASSERT_ENSURE(false, ConfigValidationFailed, "Execution.Backend",
                          gpu_error);
        }
    }

    // The scheme owns the engine from here on; `sim` keeps pointing at the
    // engine object, so the remaining setup can still use its API.  Boundary
    // registration goes through the scheme so the sweeps share the instances.
    auto moment_scheme =
        std::make_shared<
            scheme::MomentScheme<Lattice, core::real_t, core::real_t>>(
            std::move(simulation), assembly.driver->perf_registry());

    // Zone conditions other than walls (walls are carried by the cut links the
    // kernel walks).  The patch description and the name check are shared with
    // the distribution boundary path, so both representations agree on what a
    // zone means.
    for (std::size_t zi = 0; zi < prep.zones.size(); ++zi)
    {
        const auto &zd = prep.zones[zi];
        if (zd.boundary_kind.empty())
            continue;

        // Resolved once here; the registry below selects on the kind, so the
        // moment side and the distribution side cannot disagree on what a zone
        // name means.
        const BoundaryKind kind = boundaries::parse_boundary_kind(zd.boundary_kind);

        if (kind == BoundaryKind::BounceBack || kind == BoundaryKind::MovingWall ||
            kind == BoundaryKind::CurvedWall)
            continue; // handled by cut links / the wall stage

        // 设备内核实现了入口与两种出口（写下一层的补丁节点）；其余面条件
        // （对称等）只有宿主 sweep。宿主 sweep 读写宿主层，而设备层的当前层
        // 才是权威，混用只会得到过期数据，所以在挂载时显式拒绝。
        ASSERT_ENSURE(
            spec.backend != BackendKind::Cuda ||
                kind == BoundaryKind::VelocityInlet ||
                kind == BoundaryKind::ZeroGradientOutlet ||
                kind == BoundaryKind::ConvectiveOutlet,
            ConfigValidationFailed, "Execution.Backend",
            "zone '" + zd.name + "' uses boundary '" + zd.boundary_kind +
                "', which the device moment backend does not implement; use "
                "CpuSerial/CpuOmp, or one of VelocityInlet / "
                "ZeroGradientOutlet / ConvectiveOutlet");

        const auto zone_nodes = prep.index_lists.get_nodes(zd.flag_type);
        if (zone_nodes.empty())
            continue;

        boundaries::moment::BoundarySpec bspec;
        static_cast<boundaries::BoundarySpec &>(bspec) =
            boundaries::make_boundary_spec(zd, zone_nodes, nx, ny, nz, dim,
                                           static_cast<std::int16_t>(zi));

        try
        {
            moment_scheme->add_boundary(kind, bspec);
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
    // every representation; a device run answers from the flag its gather
    // kernel writes, because the host layer is not mirrored every step.
    assembly.driver->set_divergence_probe([sim]() {
        if (sim->uses_gpu())
            return sim->gpu_diverged();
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

    initialization::apply_initial_conditions(assembly, spec, prep, definition);

    // Expose engine-native capabilities to the representation-agnostic
    // observer compiler.  The engine is moved into MomentScheme below; this
    // adapter only borrows it and is destroyed before the scheme.
    assembly.observation_services =
        std::make_shared<
            observers::moment::MomentObservationServices<Lattice>>(
            *sim, nodes, dim, nx, ny, nz);

    // Observation is compiled by the collection: generic scheduling keys are
    // parsed once, observers self-configure from their own view.
    observations.compile(spec, root, assembly, prep, output_dir);

    // Residual / stationarity monitors read the same macro capability the
    // other observers use, so both representations share one definition.
    // 力矩表示按唯一块编译：整张网格就是一块，采样节点只取内核实际写的
    // 内部流体节点（固壁与 halo 没有物理速度）。
    {
        auto services = assembly.observation_services;
        std::vector<observers::SampleTarget> samples;
        observers::SampleTarget sample;
        sample.block_index = 0;
        sample.distribution = 0;
        sample.shape = {nx, ny, nz};
        sample.macro = [services]() {
            return services->macro(observers::MacroRef{0, 0});
        };
        const auto &fluid_nodes = sim->interior_nodes();
        sample.nodes.assign(fluid_nodes.begin(), fluid_nodes.end());
        samples.push_back(std::move(sample));
        pipeline::compile_convergence(spec, root, assembly, std::move(samples),
                                      output_dir, observations);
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
                 " links=", static_cast<long long>(links.size()),
                 " backend=", sim->uses_gpu() ? sim->gpu_name() : "cpu");

    return moment_scheme;
}

} // namespace

namespace pipeline
{

std::shared_ptr<core::IStepScheme> SchemeRegistry::build_moment(SchemeBuildContext &ctx)
{
    const Config &spec = ctx.spec;
    cfg::View root = ctx.root;
    const IPhysicsModel &model = ctx.model;
    const preprocessing::PreprocessingResult &prep = ctx.prep;
    SimulationAssembly &assembly = ctx.assembly;
    const std::string &output_dir = ctx.output_dir;
    Observation &observations = ctx.observations;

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
        return assemble_moment_scheme<core::lattice::D2Q9>(
            spec, root, model, prep, assembly, output_dir, observations);
    case LatticeTag::D3Q19:
        return assemble_moment_scheme<core::lattice::D3Q19>(
            spec, root, model, prep, assembly, output_dir, observations);
    case LatticeTag::D3Q27:
        return assemble_moment_scheme<core::lattice::D3Q27>(
            spec, root, model, prep, assembly, output_dir, observations);
    default:
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Lattice",
                      "unsupported lattice for the Moment representation");
    }
    return nullptr;
}

} // namespace pipeline

} // namespace opencal
