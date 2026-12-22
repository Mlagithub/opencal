// ============================================================================
//  moment_builder.cpp — compile-time construction of the moment engine
// ============================================================================
//
//  This file owns only the moment lowering: it binds the shared moment
//  storage to the HOME engine, applies the moment-specific boundaries, and
//  appends its observers to the run's Observation collection.  Storage allocation,
//  default and explicit initial conditions live in the common compile phases.

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/backend/moment_gpu.hpp>
#include <OpenCAL/boundaries/zone_boundary.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/moment_halo_exchange.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/physics_config.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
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
#include "moment_block_geometry.hpp"


#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace opencal
{

namespace
{

/// Build the moment scheme for one concrete lattice and subgrid model.
template <class Lattice, class SgsModel>
std::shared_ptr<core::IStepScheme> assemble_moment_scheme(
    const Config &spec, cfg::View root, const IPhysicsModel &model,
    const preprocessing::PreprocessingResult &prep,
    SimulationAssembly &assembly, const std::string &output_dir,
    pipeline::Observation &observations,
    const dynamics::NormalizedPhysics &physics,
    const core::Vector<core::real_t, 3> &body_force, SgsModel sgs)
{
    using Simulation =
        scheme::HOMEEngine<Lattice, core::real_t, core::real_t, SgsModel>;
    constexpr int dim = Lattice::D;
    constexpr bool has_sgs =
        !std::is_same_v<SgsModel, dynamics::relaxation::NoSgs>;

    const core::Index nx = spec.grid.Nx;
    const core::Index ny = spec.grid.Ny;
    const core::Index nz = spec.grid.Nz == 0 ? 1 : spec.grid.Nz;
    const core::Index nodes = nx * ny * nz;
    const std::array<bool, 3> global_periodic{
        spec.grid.per_x, spec.grid.per_y,
        dim == 3 ? spec.grid.per_z : false};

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

    // The global geometry is built once from the physical grid so every block
    // sees the same wall links and zone labels as a single-block run.  A
    // block's own solid mask and cut links are derived from it below.
    const std::vector<core::SurfaceData> links =
        preprocessing::build_cut_link_plan<Lattice>(prep, nx, ny, nz,
                                                    global_periodic);
    std::size_t global_zone_count = 0;
    for (const core::SurfaceData &link : links)
        if (link.zone_id >= 0)
            global_zone_count =
                std::max(global_zone_count,
                         static_cast<std::size_t>(link.zone_id) + 1);

    // The configured global domain is finalized before any decomposition so
    // every block and the output metadata agree on the physical extent.
    GridSpec global_grid = assembly.global_domain;
    ASSERT_ENSURE(global_grid.Nx > 0 && global_grid.Ny > 0 &&
                      global_grid.Nz > 0,
                  ConfigValidationFailed, "SimulationAssembly",
                  "assembly has no global domain extent");
    global_grid.per_x = global_periodic[0];
    global_grid.per_y = global_periodic[1];
    global_grid.per_z = global_periodic[2];

    pipeline::moment_geometry::GlobalExtent extent;
    extent.nx = nx;
    extent.ny = ny;
    extent.nz = nz;
    extent.per_x = global_periodic[0];
    extent.per_y = global_periodic[1];
    extent.per_z = global_periodic[2];

    ASSERT_ENSURE(!assembly.blocks.empty(), ConfigValidationFailed,
                  "SimulationAssembly", "assembly has no local block");

    const std::size_t n_local_blocks = assembly.blocks.size();
    std::vector<domain::BlockDomain> domains;
    domains.reserve(n_local_blocks);
    std::vector<std::vector<std::uint8_t>> local_solids;
    local_solids.reserve(n_local_blocks);
    std::vector<std::vector<std::uint8_t>> owned_masks;
    owned_masks.reserve(n_local_blocks);

    for (std::size_t bi = 0; bi < n_local_blocks; ++bi)
    {
        const auto &blk = assembly.blocks[bi];
        domain::BlockDomain bd = blk.domain();
        const core::Index total = bd.total_nodes();
        ASSERT_ENSURE(total > 0, ConfigValidationFailed, "SimulationAssembly",
                      "moment block has no nodes");

        std::vector<std::uint8_t> local_solid(
            static_cast<std::size_t>(total), 0);
        for (core::Index n = 0; n < total; ++n)
        {
            int gx = 0, gy = 0, gz = 0;
            if (bd.local_to_global_wrapped(n, global_grid, gx, gy, gz))
                local_solid[static_cast<std::size_t>(n)] =
                    solid[static_cast<std::size_t>(
                        domain::BlockDomain::global_index(gx, gy, gz, nx, ny))];
            else
                local_solid[static_cast<std::size_t>(n)] = 1;
        }

        // Owned means: inner cell, fluid, and not on a global physical face.
        // A physical face still collides so its inner neighbours can gather
        // from it, but a boundary sweep writes its next-layer value.
        std::vector<std::uint8_t> owned(static_cast<std::size_t>(total), 0);
        for (core::Index n = 0; n < total; ++n)
        {
            if (local_solid[static_cast<std::size_t>(n)] != 0)
                continue;
            int lx = 0, ly = 0, lz = 0;
            bd.index_to_coord(n, lx, ly, lz);
            if (lx < static_cast<int>(bd.inner_x_begin()) ||
                lx >= static_cast<int>(bd.inner_x_end()) ||
                ly < static_cast<int>(bd.inner_y_begin()) ||
                ly >= static_cast<int>(bd.inner_y_end()) ||
                lz < static_cast<int>(bd.inner_z_begin()) ||
                lz >= static_cast<int>(bd.inner_z_end()))
                continue;

            int gx = 0, gy = 0, gz = 0;
            bd.local_to_global(lx - bd.halo_x(), ly - bd.halo_y(),
                               lz - bd.halo_z(), gx, gy, gz);
            if (gx < 0 || gx >= static_cast<int>(nx) || gy < 0 ||
                gy >= static_cast<int>(ny) || gz < 0 ||
                gz >= static_cast<int>(nz))
                continue;
            if (!global_periodic[0] &&
                (gx == 0 || gx == static_cast<int>(nx) - 1))
                continue;
            if (!global_periodic[1] &&
                (gy == 0 || gy == static_cast<int>(ny) - 1))
                continue;
            if constexpr (dim >= 3)
            {
                if (!global_periodic[2] &&
                    (gz == 0 || gz == static_cast<int>(nz) - 1))
                    continue;
            }
            owned[static_cast<std::size_t>(n)] = 1;
        }

        domains.push_back(std::move(bd));
        local_solids.push_back(std::move(local_solid));
        owned_masks.push_back(std::move(owned));
    }

    // The global link table covers every block, but a rank only owns its local
    // subset.  The full decomposition from the assembly lets the partition
    // skip links owned elsewhere while still rejecting a node no block covers.
    pipeline::moment_geometry::BlockLayout layout;
    layout.local_domains = domains;
    if (!assembly.mpi_blocks.empty())
    {
        layout.global_domains.reserve(assembly.mpi_blocks.size());
        layout.owner_ranks.reserve(assembly.mpi_blocks.size());
        for (const auto &info : assembly.mpi_blocks)
        {
            layout.global_domains.push_back(info.block);
            layout.owner_ranks.push_back(info.owner_rank);
        }
    }
    else
    {
        layout.global_domains = domains;
    }

    ASSERT_ENSURE(extent.nx == global_grid.Nx &&
                      extent.ny == global_grid.Ny &&
                      extent.nz == global_grid.Nz,
                  ConfigValidationFailed, "SimulationAssembly",
                  "moment grid extent disagrees with the assembly global "
                  "domain");
    const std::string layout_error =
        pipeline::moment_geometry::block_layout_error(layout, extent);
    ASSERT_ENSURE(layout_error.empty(), ConfigValidationFailed,
                  "SimulationAssembly", layout_error);

    // Cuda 后端要求同一 rank 的块尺寸一致；判定只读各 rank 一致的全局块表与
    // 归属 rank，避免每 rank 块数不同时部分 rank 先行失败、其余 rank 卡在后续
    // 集合通信上。CPU 后端不设这项限制，同 rank 可以持有不同尺寸的块。
    if (spec.backend == BackendKind::Cuda)
    {
        const std::string device_error =
            pipeline::moment_geometry::device_block_size_error(layout);
        ASSERT_ENSURE(device_error.empty(), ConfigValidationFailed,
                      "Execution.Blocks", device_error);
    }

    auto partition = pipeline::moment_geometry::partition_cut_links(
        layout, extent, links);
    ASSERT_ENSURE(partition.ok(), ConfigValidationFailed,
                  "SimulationAssembly", partition.error);

    std::vector<std::unique_ptr<typename Simulation::block_t>> blocks;
    blocks.reserve(n_local_blocks);
    for (std::size_t bi = 0; bi < n_local_blocks; ++bi)
    {
        auto &blk = assembly.blocks[bi];
        auto *dist = blk.find(definition.blocks.front().name);
        ASSERT_ENSURE(dist != nullptr, ConfigValidationFailed,
                      "ModelDefinition.blocks.name",
                      "state factory did not create the declared block");
        auto &moment_state =
            dist->moment_state<dim, core::real_t, core::real_t>();
        auto storage = moment_state.shared_storage();
        ASSERT_ENSURE(storage != nullptr &&
                          storage->num_nodes() == domains[bi].total_nodes(),
                      ConfigValidationFailed, "SimulationAssembly",
                      "moment storage does not match block " +
                          std::to_string(domains[bi].block_id()));

        typename Simulation::grid_t grid;
        grid.nx = static_cast<int>(domains[bi].nx());
        grid.ny = static_cast<int>(domains[bi].ny());
        grid.nz = static_cast<int>(domains[bi].nz());
        grid.periodic = {blk.per_x, blk.per_y,
                         dim == 3 ? blk.per_z : false};

        auto block = std::make_unique<typename Simulation::block_t>(
            domains[bi], grid, std::move(local_solids[bi]),
            std::move(partition.links[bi]), storage, omega, sgs);
        block->kernel->set_owned_mask(std::move(owned_masks[bi]));
        block->update_nodes = block->kernel->interior_nodes();
        block->wall_force.zones.resize(global_zone_count);
        block->zone_wall_velocity.assign(
            global_zone_count, std::array<core::real_t, dim>{});
        blocks.push_back(std::move(block));
    }

    // Every block carries the same zone table; a rank that sees a different
    // zone count would make the packed force allreduce exchange buffers of
    // different lengths.  The check uses two collectives so every rank
    // participates even when one rank's local table is already inconsistent.
    bool local_zones_ok = true;
    for (std::size_t bi = 0; bi < blocks.size(); ++bi)
        local_zones_ok = local_zones_ok &&
                         blocks[bi]->wall_force.num_zones() ==
                             global_zone_count;

    std::unique_ptr<typename Simulation::halo_t> halo;
    if (assembly.use_mpi)
    {
        const int ranks = communication::MpiGuard::instance().size();
        const core::real_t zone_sum = communication::global_sum(
            static_cast<core::real_t>(global_zone_count));
        const bool all_local_zones = communication::global_land(local_zones_ok);
        ASSERT_ENSURE(
            all_local_zones &&
                zone_sum == static_cast<core::real_t>(global_zone_count) *
                                static_cast<core::real_t>(ranks),
            ConfigValidationFailed, "SimulationAssembly",
            "wall-force zone tables disagree across ranks; every rank must "
            "build the same zone count before the packed force reduction");

        std::vector<typename Simulation::block_t *> block_ptrs;
        block_ptrs.reserve(blocks.size());
        std::vector<communication::MpiBlockInfo> local_infos;
        local_infos.reserve(blocks.size());
        for (std::size_t bi = 0; bi < blocks.size(); ++bi)
        {
            ASSERT_ENSURE(assembly.blocks[bi].distributed,
                          ConfigValidationFailed, "SimulationAssembly",
                          "an MPI assembly block has no decomposition metadata");
            block_ptrs.push_back(blocks[bi].get());
            local_infos.push_back(assembly.blocks[bi].info);
        }

        auto moment_halo = std::make_unique<
            communication::MomentMpiHalo<Lattice, core::real_t, core::real_t,
                                         SgsModel>>();
        try
        {
            moment_halo->init(std::move(block_ptrs), local_infos,
                              communication::create_transport(local_infos));
        }
        catch (const std::exception &error)
        {
            ASSERT_ENSURE(false, ConfigValidationFailed,
                          "Domain.Decomposition", error.what());
        }
        halo = std::move(moment_halo);
    }
    else
    {
        ASSERT_ENSURE(local_zones_ok, ConfigValidationFailed,
                      "SimulationAssembly",
                      "a moment block does not carry the global wall-force "
                      "zone table");
    }

    auto simulation = std::make_unique<Simulation>(
        global_grid, std::move(blocks), std::move(halo), omega);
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
    for (std::size_t bi = 0; bi < sim->num_local_blocks(); ++bi)
        sim->block(static_cast<int>(bi))
            .kernel->set_reconstruction_order(order);

    if (physics.dynamics != "BGK")
    {
        for (std::size_t bi = 0; bi < sim->num_local_blocks(); ++bi)
        {
            auto &blk = sim->block(static_cast<int>(bi));
            auto collision = dynamics::make_moment_collision<
                Lattice, core::real_t, core::real_t, SgsModel, has_sgs>(
                physics.dynamics, omega, sgs,
                core::span<const std::uint8_t>(blk.solid.data(),
                                               blk.solid.size()));
            blk.kernel->set_collision(std::move(collision), physics.dynamics);
        }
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
        std::make_shared<scheme::MomentScheme<Lattice, core::real_t,
                                              core::real_t, SgsModel>>(
            std::move(simulation), assembly.driver->perf_registry());

    // 断点保存直接编码宿主层；设备运行时权威层留在设备上，所以在读取宿主
    // 分布状态的观察器命中前同步一次当前层。回调只在声明需要宿主分布的
    // 观察器命中时触发，普通推进步没有额外 D2H。
    assembly.driver->set_pdf_fetch_callback([sim]() { sim->sync_to_host(); });

    std::vector<const std::vector<std::uint8_t> *> solid_ptrs;
    solid_ptrs.reserve(sim->num_local_blocks());
    for (std::size_t bi = 0; bi < sim->num_local_blocks(); ++bi)
        solid_ptrs.push_back(&sim->block(static_cast<int>(bi)).solid);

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

        // 设备内核实现了入口与出口（写下一层的补丁节点）；其余面条件
        // （对称等）只有宿主 sweep。宿主 sweep 读写宿主层，而设备层的当前层
        // 才是权威，混用只会得到过期数据，所以在挂载时显式拒绝。
        backend::MomentGpuPatch::Kind device_patch_kind =
            backend::MomentGpuPatch::VelocityInlet;
        const bool device_handled =
            backend::moment_gpu_patch_kind(kind, device_patch_kind);
        ASSERT_ENSURE(
            spec.backend != BackendKind::Cuda || device_handled,
            ConfigValidationFailed, "Execution.Backend",
            "zone '" + zd.name + "' uses boundary '" + zd.boundary_kind +
                "', which the device moment backend does not implement; use "
                "CpuSerial/CpuOmp, or a face condition with a device patch "
                "(VelocityInlet, ZeroGradientOutlet, ConvectiveOutlet, "
                "PressureOutlet)");

        const auto zone_nodes = prep.index_lists.get_nodes(zd.flag_type);
        if (zone_nodes.empty())
            continue;

        boundaries::moment::BoundarySpec bspec;
        static_cast<boundaries::BoundarySpec &>(bspec) =
            boundaries::make_boundary_spec(zd, zone_nodes, nx, ny, nz, dim,
                                           static_cast<std::int16_t>(zi));

        auto projection = pipeline::moment_geometry::project_boundary_spec(
            layout, extent, solid_ptrs, zd.name, zd.boundary_kind, kind,
            bspec);
        ASSERT_ENSURE(projection.ok(), ConfigValidationFailed,
                      "Zones.boundary", projection.error);

        for (std::size_t bi = 0; bi < projection.specs.size(); ++bi)
        {
            const auto &local_spec = projection.specs[bi];
            if (local_spec.patch.empty())
                continue;

            if (kind == BoundaryKind::PressureOutlet)
            {
                auto &blk = sim->block(static_cast<int>(bi));
                const std::string error =
                    pipeline::moment_geometry::pressure_outlet_error(
                        zd.name, zd.boundary_kind, local_spec, blk.solid,
                        assembly.blocks[bi].flag_field.get(), blk.bd);
                ASSERT_ENSURE(error.empty(), ConfigValidationFailed,
                              "Zones.boundary", error);
            }

            try
            {
                moment_scheme->add_boundary(static_cast<int>(bi), kind,
                                            local_spec);
            }
            catch (const std::exception &error)
            {
                ASSERT_ENSURE(false, ConfigValidationFailed, "Zones.boundary",
                              std::string("zone '") + zd.name +
                                  "' cannot be applied to the Moment representation: " +
                                  error.what());
            }
        }
    }

    // A representation without a convergence monitor still has to stop on a
    // non-finite state.  The policy is the same contract the run loop uses for
    // every representation; a device run answers from the flag its gather
    // kernel writes, because the host layer is not mirrored every step.
    assembly.driver->set_divergence_probe([sim, dim]() {
        if (sim->uses_gpu())
            return sim->gpu_diverged();
        for (std::size_t bi = 0; bi < sim->num_local_blocks(); ++bi)
        {
            auto &block = sim->block(static_cast<int>(bi));
            auto view = block.current_view();
            for (const core::Index n : block.update_nodes)
            {
                if (!std::isfinite(view.rho(n)))
                    return true;
                for (int d = 0; d < dim; ++d)
                    if (!std::isfinite(view.u(n, d)))
                        return true;
            }
        }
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
    // Explicit initial conditions rewrite the host layers behind the device
    // engine's back, so the next collide must upload the whole block again.
    sim->mark_host_dirty();

    // Expose engine-native capabilities to the representation-agnostic
    // observer compiler.  The engine is moved into MomentScheme below; this
    // adapter only borrows it and is destroyed before the scheme.
    assembly.observation_services =
        std::make_shared<
            observers::moment::MomentObservationServices<Lattice, SgsModel>>(
            *sim, nodes, dim, nx, ny, nz);

    // Observation is compiled by the collection: generic scheduling keys are
    // parsed once, observers self-configure from their own view.
    observations.compile(spec, root, assembly, prep, output_dir);

    // Residual / stationarity monitors read the same macro capability the
    // other observers use, so both representations share one definition.
    // 每个本地块一个采样目标：节点只取该块内核实际写的内部流体节点
    // （固壁与 halo 没有物理速度），残差按块各自求和后再做集合归约。
    {
        auto services = assembly.observation_services;
        std::vector<observers::SampleTarget> samples =
            observers::make_sample_targets(assembly, *services);
        ASSERT_ENSURE(samples.size() == sim->num_local_blocks(),
                      ConfigValidationFailed, "SimulationAssembly",
                      "convergence targets do not match the local block count");
        for (std::size_t bi = 0; bi < samples.size(); ++bi)
        {
            const auto &fluid_nodes =
                sim->block(static_cast<int>(bi)).update_nodes;
            samples[bi].nodes.assign(fluid_nodes.begin(), fluid_nodes.end());
        }
        pipeline::compile_convergence(spec, root, assembly, std::move(samples),
                                      output_dir, observations);
    }

    // 碰撞规则由同一个配置项统一写入所有本地块，日志取第 0 块报告即可，
    // 不经过只代表第 0 块的引擎整体视图。
    OPENCAL_INFO("Moment engine: ", static_cast<long long>(nx), "x",
                 static_cast<long long>(ny), "x", static_cast<long long>(nz),
                 " lattice=", Lattice::Q, " order=", order,
                 " collision=", sim->block(0).kernel->collision_name(),
                 " sgs=", dynamics::sgs_variant_name(physics.sgs),
                 " omega=", omega, " periodic=", global_periodic[0],
                 global_periodic[1], global_periodic[2],
                 " solid=", static_cast<long long>(
                                std::count(solid.begin(), solid.end(),
                                           std::uint8_t{1})),
                 " links=", static_cast<long long>(links.size()),
                 " backend=", sim->uses_gpu() ? sim->gpu_name() : "cpu");

    for (std::size_t bi = 0; bi < sim->num_local_blocks(); ++bi)
    {
        const auto &block = sim->block(static_cast<int>(bi));
        const auto &src = assembly.blocks[bi];
        const std::size_t cross_halos =
            src.distributed ? src.info.communication_halos.size() : 0;
        const std::size_t local_halos =
            src.distributed ? src.info.local_halos.size() : 0;
        OPENCAL_INFO(
            "Moment block ", static_cast<long long>(block.bd.block_id()),
            ": local=", static_cast<long long>(block.bd.nx()), "x",
            static_cast<long long>(block.bd.ny()), "x",
            static_cast<long long>(block.bd.nz()), " halo=", block.bd.halo_x(),
            block.bd.halo_y(), block.bd.halo_z(),
            " owned=", static_cast<long long>(block.update_nodes.size()),
            " links=", static_cast<long long>(block.links.size()),
            " periodic=", block.grid.periodic[0], block.grid.periodic[1],
            block.grid.periodic[2],
            " halo_dirs: cross_rank=", static_cast<long long>(cross_halos),
            " local=", static_cast<long long>(local_halos));
    }

    return moment_scheme;
}

/// Select the concrete subgrid model the validated configuration asks for.
/// The model type threads through the engine, block, halo strategy and
/// observability adapter, so the choice has to be made here rather than inside
/// the assembly body where it would be erased behind a runtime branch.
template <class Lattice>
std::shared_ptr<core::IStepScheme> dispatch_moment_scheme(
    const Config &spec, cfg::View root, const IPhysicsModel &model,
    const preprocessing::PreprocessingResult &prep,
    SimulationAssembly &assembly, const std::string &output_dir,
    pipeline::Observation &observations,
    const dynamics::NormalizedPhysics &physics,
    const core::Vector<core::real_t, 3> &body_force)
{
    switch (physics.sgs)
    {
    case SgsVariant::None:
        return assemble_moment_scheme<Lattice,
                                      dynamics::relaxation::NoSgs>(
            spec, root, model, prep, assembly, output_dir, observations,
            physics, body_force, dynamics::relaxation::NoSgs{});
    case SgsVariant::Smagorinsky:
        return assemble_moment_scheme<Lattice, dynamics::SmagorinskySgs>(
            spec, root, model, prep, assembly, output_dir, observations,
            physics, body_force,
            dynamics::SmagorinskySgs(physics.smagorinsky_cs));
    case SgsVariant::Wale:
        return assemble_moment_scheme<Lattice, dynamics::WaleSgs>(
            spec, root, model, prep, assembly, output_dir, observations,
            physics, body_force, dynamics::WaleSgs(physics.wale_cw));
    }
    ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Sgs",
                  "the Moment representation does not implement this SGS "
                  "selection");
    return nullptr;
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

    // Resolve and validate the physics selection once before instantiating a
    // subgrid model, so an illegal combination is rejected before any block or
    // halo structure is built and every backend sees the same capability rules.
    const dynamics::NormalizedPhysics physics =
        dynamics::parse_physics_config(root);
    const core::Vector<core::real_t, 3> body_force =
        core::get_vec_or<core::real_t, 3>(
            root, "Physics.BodyForce", core::Vector<core::real_t, 3>{});
    bool has_body_force = false;
    for (int d = 0; d < dim; ++d)
        has_body_force =
            has_body_force || body_force[d] != core::real_t(0);
    dynamics::validate_physics(RepresentationKind::Moment, tag, physics,
                               spec.backend, has_body_force);

    switch (tag)
    {
    case LatticeTag::D2Q9:
        return dispatch_moment_scheme<core::lattice::D2Q9>(
            spec, root, model, prep, assembly, output_dir, observations,
            physics, body_force);
    case LatticeTag::D3Q19:
        return dispatch_moment_scheme<core::lattice::D3Q19>(
            spec, root, model, prep, assembly, output_dir, observations,
            physics, body_force);
    case LatticeTag::D3Q27:
        return dispatch_moment_scheme<core::lattice::D3Q27>(
            spec, root, model, prep, assembly, output_dir, observations,
            physics, body_force);
    default:
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Lattice",
                      "unsupported lattice for the Moment representation");
    }
    return nullptr;
}

} // namespace pipeline

} // namespace opencal
