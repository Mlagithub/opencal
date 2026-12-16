// ============================================================================
//  compile_case.cpp — cold-path construction of a SimulationAssembly
// ============================================================================
//
//  This file owns every compile phase.  `Simulation::compile()` just creates
//  the assembly and delegates here, so adding an algorithm, a model or a
//  boundary never grows the facade.

#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/observers/performance_observer.hpp>
#include <OpenCAL/observers/force_coefficients.hpp>
#include <OpenCAL/observers/momentum_exchange_force.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/communication/mpi_halo_exchange.hpp>
#include <OpenCAL/communication/halo_pack_cpu.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/boundaries/register_builtins.hpp>
#include <OpenCAL/decomposition/greedy_balancer.hpp>
#include <OpenCAL/decomposition/load_balancer.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/local_domain.hpp>
#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/observers/statistics_convergence_monitor.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>
#include <OpenCAL/preprocessing/stl_parser.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/backend/gpu_sweep.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/backend/gpu_sweep_boundary.hpp>
#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/backend/cuda_device_buffer.hpp>
#endif

#include "compile_case.hpp"
#include "compile_context.hpp"

#include <optional>
#include <unordered_map>

namespace opencal
{

    namespace
    {

        // Forward declarations of the compile phases.
        static void compile_preprocessing(CompileContext &ctx);
        static void compile_materials(CompileContext &ctx);
        static void compile_mpi_decomposition(CompileContext &ctx);
        static void compile_mpi_local_data(CompileContext &ctx);
        static void compile_assembly_base(CompileContext &ctx);
        static void compile_common_storage(CompileContext &ctx);

    } // anonymous namespace

    // ============================================================================
    //  Zone → preprocessing pipeline
    // ============================================================================

    /// Map a zone's boundary name to the node flag the grid classifier expects.
    /// Returns NodeFlag::FLUID for a name the catalogue does not know; the
    /// caller turns that into a configuration error, so an unsupported name is
    /// rejected before any builder runs.
    static NodeFlag map_boundary_kind_to_flag(const std::string &bk)
    {
        BoundaryKind kind;
        try
        {
            kind = boundaries::parse_boundary_kind(bk);
        }
        catch (const std::invalid_argument &)
        {
            return NodeFlag::FLUID;
        }

        switch (kind)
        {
        case BoundaryKind::BounceBack:
            return NodeFlag::SOLID_BOUNCE_BACK;
        case BoundaryKind::CurvedWall:
            return NodeFlag::SOLID_CURVED;
        case BoundaryKind::MovingWall:
            return NodeFlag::MOVING_WALL;
        case BoundaryKind::VelocityInlet:
        case BoundaryKind::NeeVelocityInlet:
            return NodeFlag::INLET_VELOCITY;
        case BoundaryKind::ZeroGradientOutlet:
        case BoundaryKind::ConvectiveOutlet:
        case BoundaryKind::PressureOutlet:
            return NodeFlag::OUTLET;
        case BoundaryKind::Symmetry:
            return NodeFlag::SYMMETRY;
        case BoundaryKind::Periodic:
            return NodeFlag::PERIODIC;
        }
        return NodeFlag::FLUID;
    }

    static void add_zones_to_pipeline(preprocessing::PreprocessingPipeline &pp,
                                      cfg::View zones_view,
                                      BackendKind backend,
                                      core::real_t dx)
    {
        auto arr = zones_view.array_view();
        if (!arr)
            return;
        for (size_t i = 0; i < arr->size(); ++i)
        {
            auto zv = zones_view.at(i);
            if (!zv)
                continue;
            std::string name, bk;
            name = core::get_val_or<std::string>(zv.value(), "name", name);
            bk = core::get_val_or<std::string>(zv.value(), "boundary", bk);
            NodeFlag flag = map_boundary_kind_to_flag(bk);
            if (flag == NodeFlag::FLUID && !bk.empty())
            {
                OPENCAL_ERROR("add_zones_to_pipeline: unknown boundary kind '", bk, "' for zone '", name, "'");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Zones.Boundary", "Unknown boundary kind: " + bk);
            }

            core::Vector<core::real_t, 3> vel = core::get_vec_or<core::real_t, 3>(zv.value(), "velocity");
            core::real_t density = core::get_val_or<core::real_t>(zv.value(), "density", 1.0);
            double temperature = core::get_val_or<double>(zv.value(), "temperature", 0.0);
            int wall_dir = core::get_val_or<int>(zv.value(), "wall_dir", 1);
            int wall_axis = core::get_val_or<int>(zv.value(), "wall_axis", 0);
            std::string material_name = core::get_val_or<std::string>(zv.value(), "material", std::string{});

            // 入口速度剖面：在配置边界一次性校验，设备后端没有逐节点入口，
            // 静默忽略会让“抛物入口”算成均匀入口。
            preprocessing::InletProfile profile;
            if (auto pv = zv->subobj("profile"))
            {
                profile.kind = core::get_val_or<std::string>(pv.value(), "kind", std::string{});
                profile.axis = core::get_val_or<int>(pv.value(), "axis", 1);
                profile.ramp_steps = core::get_val_or<int>(pv.value(), "ramp_steps", 0);
            }
            if (!profile.kind.empty())
            {
                ASSERT_ENSURE(profile.kind == "parabolic", ConfigValidationFailed,
                              "Zones.profile",
                              "zone '" + name + "' has unknown inlet profile '" + profile.kind + "'");
                ASSERT_ENSURE(profile.axis >= 0 && profile.axis <= 2, ConfigValidationFailed,
                              "Zones.profile",
                              "zone '" + name + "' profile axis must be 0, 1 or 2");
            }
            if (!profile.kind.empty() || profile.ramp_steps > 0)
            {
                ASSERT_ENSURE(backend != BackendKind::Cuda, ConfigValidationFailed,
                              "Zones.profile",
                              "zone '" + name + "' prescribes an inlet velocity profile, "
                              "which the device backend does not implement; use CpuSerial/CpuOmp");
            }

            auto geom = zv->subobj("geometry");
            if (!geom)
                continue;
            auto gt = core::get_opt<std::string>(geom.value(), "type");
            if (!gt)
                continue;
            std::shared_ptr<preprocessing::IGeometryIndicator> ind;
            if (*gt == "Box")
            {
                if (!geom->lookup("min") || !geom->lookup("max"))
                    continue;
                ind = std::make_shared<preprocessing::BoxIndicator>(
                    core::get_vec_or<core::real_t, 3>(geom.value(), "min"),
                    core::get_vec_or<core::real_t, 3>(geom.value(), "max"));
            }
            else if (*gt == "Plane")
            {
                if (!geom->lookup("origin") || !geom->lookup("normal"))
                    continue;
                ind = std::make_shared<preprocessing::PlaneIndicator>(
                    core::get_vec_or<core::real_t, 3>(geom.value(), "origin"),
                    core::get_vec_or<core::real_t, 3>(geom.value(), "normal"));
            }
            else if (*gt == "Cylinder")
            {
                auto c = core::get_vec_or<core::real_t, 3>(geom.value(), "center");
                core::real_t r = core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
                int ax = core::axis_index(core::get_val_or<std::string>(geom.value(), "axis", "z"));
                core::real_t h = core::get_val_or<core::real_t>(geom.value(), "height", 0.0f);
                ind = std::make_shared<preprocessing::CylinderIndicator>(c, r, ax, h);
            }
            else if (*gt == "Sphere")
            {
                auto c = core::get_vec_or<core::real_t, 3>(geom.value(), "center");
                core::real_t r = core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
                ind = std::make_shared<preprocessing::SphereIndicator>(c, r);
            }
            else if (*gt == "STL")
            {
                const std::string file = core::get_val_or<std::string>(
                    geom.value(), "file", std::string{});
                ASSERT_ENSURE(!file.empty(), ConfigValidationFailed,
                              "Zones.geometry.file",
                              "zone '" + name +
                                  "' uses geometry type STL but names no file");
                auto stl = preprocessing::STLParser::parse_binary(file);
                ASSERT_ENSURE(!stl.triangles.empty(), ConfigValidationFailed,
                              "Zones.geometry.file",
                              "zone '" + name + "' STL '" + file +
                                  "' contains no triangles");
                const auto offset = core::get_vec_or<core::real_t, 3>(
                    geom.value(), "translate");
                if (offset[0] != 0.0f || offset[1] != 0.0f || offset[2] != 0.0f)
                    preprocessing::translate(stl, offset);
                // 半格厚的外壳：机翼、尾翼厚度常常小于一个格子，只按内部
                // 判据会把它们整个丢掉，外流场就只剩机身。
                ind = std::make_shared<preprocessing::MeshIndicator>(
                    stl.triangles, 0.5f * dx);
            }
            if (ind)
                pp.add_zone(name, std::move(ind), flag, bk, vel, density, wall_dir, wall_axis, temperature, material_name, profile);
        }
    }

    // ============================================================================
    //  Compile phases
    // ============================================================================

    namespace
    {

        // ═══ Common storage allocation + model default state ═══
        //
        // Every representation gets the same storage phase.  The model fills a
        // representation-neutral InitialFieldSet (its default state), the projector
        // writes it into PDF or moment storage, then initialize_fields() binds
        // channels and configures relaxation.
        static void compile_common_storage(CompileContext &ctx)
        {
            auto &s = ctx.spec;
            auto &sim = ctx.sim;

            if (!ctx.use_mpi)
                ctx.num_nodes = ctx.Nx * ctx.Ny * (ctx.Nz == 0 ? 1 : ctx.Nz);

            compile_mpi_local_data(ctx);
            compile_assembly_base(ctx);

            // 本地块的状态容器：尺寸、周期、标志场与分布函数都挂在块上。
            // 装配先建块，再由工厂向这一块分配分布。
            sim.blocks.emplace_back();
            auto &block = sim.block();

            // Give both representations a valid flag field.  The PDF classifier
            // replaces it with the inner/outer classification later; moment keeps
            // this local view so generic observers can inspect the domain.
            block.flag_field =
                std::make_shared<domain::FlagField>(ctx.physical_flag_field);

            bool eff_per_x = s.grid.per_x;
            bool eff_per_y = s.grid.per_y;
            bool eff_per_z = s.grid.per_z;
            if (ctx.use_mpi)
            {
                auto bd = ctx.my_block_info.block;
                if (bd.halo_x() > 0)
                    eff_per_x = false;
                if (bd.halo_y() > 0)
                    eff_per_y = false;
                if (bd.halo_z() > 0)
                    eff_per_z = false;
            }

            block.nx = ctx.Nx;
            block.ny = ctx.Ny;
            block.nz = ctx.Nz == 0 ? 1 : ctx.Nz;
            block.per_x = eff_per_x;
            block.per_y = eff_per_y;
            block.per_z = eff_per_z;

            OPENCAL_INFO("Allocating model state...");
            const ModelDefinition definition = ctx.model.definition();
            ctx.model_blocks = pipeline::StateFactory::create(block, definition);

            initialization::InitialFieldSet fields;
            fields.reset(block.num_nodes(), /*write_all=*/1);
            ctx.model.initialize_default_state(s, fields);
            initialization::project_initial_fields(sim, fields, definition);

            ctx.model.initialize_fields(sim, ctx.model_blocks, s,
                                        ctx.prep->zones, /*sdf*/ nullptr);
            OPENCAL_INFO("Storage allocated: ", sim.block().distributions.size(),
                         " distribution(s).");

            if (s.representation == RepresentationKind::Pdf)
                initialization::apply_initial_conditions(
                    sim, s, *ctx.prep, ctx.physical_flag_field, definition);
        }

        // ═══ 1. Preprocessing ═══

        static void compile_preprocessing(CompileContext &ctx)
        {
            auto &s = ctx.spec;
            ctx.Nx = s.grid.Nx;
            ctx.Ny = s.grid.Ny;
            ctx.Nz = s.grid.Nz;
            ctx.num_nodes = s.grid.num_nodes();

            OPENCAL_INFO("Compiling '", s.name, "': ",
                         static_cast<long long>(ctx.Nx), "x",
                         static_cast<long long>(ctx.Ny), "x",
                         static_cast<long long>(ctx.Nz));

            preprocessing::PreprocessingPipeline pp;
            pp.set_domain(ctx.Nx, ctx.Ny, ctx.Nz, s.grid.domain_min, s.grid.dx);
            if (auto zv = ctx.root.subobj("Zones"))
                add_zones_to_pipeline(pp, *zv, s.backend, s.grid.dx[0]);
            ctx.prep = pp.execute();

            OPENCAL_INFO("Preprocessing: fluid=",
                         static_cast<long long>(ctx.prep->index_lists.fluid().size()),
                         " solid=",
                         static_cast<long long>(ctx.prep->index_lists.solid_bounce_back().size()));
        }

        // ═══ 2. Material system ═══

        static void compile_materials(CompileContext &ctx)
        {
            MaterialTable mat_table;
            std::unordered_map<std::string, int> name_to_id;
            mat_table.push_back(Material{"default"});
            name_to_id[""] = 0;

            if (auto mat_section = ctx.root.subobj("Materials"))
            {
                auto obj_res = mat_section->object_view();
                if (obj_res && *obj_res)
                {
                    for (const auto &[mat_name, mat_val] : (*obj_res)->props)
                    {
                        if (mat_name.empty() || name_to_id.count(mat_name))
                            continue;
                        auto mat_obj_ptr = std::get_if<std::shared_ptr<const cfg::Object>>(&mat_val);
                        if (!mat_obj_ptr || !*mat_obj_ptr)
                            continue;
                        const auto &props = (*mat_obj_ptr)->props;
                        Material m;
                        m.name = mat_name;
                        auto read_num = [&](const char *key) -> std::optional<core::real_t>
                        {
                            auto it = props.find(key);
                            if (it == props.end())
                                return std::nullopt;
                            if (auto pd = std::get_if<double>(&it->second))
                                return static_cast<core::real_t>(*pd);
                            if (auto pi = std::get_if<int64_t>(&it->second))
                                return static_cast<core::real_t>(*pi);
                            return std::nullopt;
                        };
                        m.temperature = read_num("temperature");
                        m.viscosity = read_num("viscosity");
                        m.density = read_num("density");
                        m.thermal_diffusivity = read_num("thermal_diffusivity");
                        m.phase_value = read_num("phase_value");
                        m.contact_angle = read_num("contact_angle");
                        int id = static_cast<int>(mat_table.size());
                        name_to_id[mat_name] = id;
                        mat_table.push_back(std::move(m));
                        OPENCAL_INFO("Material: '", mat_name, "' registered");
                    }
                }
            }

            for (const auto &zd : ctx.prep->zones)
            {
                std::string mat_key = zd.material_name.empty() ? zd.name : zd.material_name;
                int id = -1;
                auto it = name_to_id.find(mat_key);
                if (it != name_to_id.end())
                {
                    id = it->second;
                }
                else
                {
                    id = static_cast<int>(mat_table.size());
                    name_to_id[mat_key] = id;
                    mat_table.push_back(Material{mat_key});
                }
                if (zd.temperature != 0.0)
                    mat_table[id].temperature = zd.temperature;
                if (zd.density != 1.0)
                    mat_table[id].density = zd.density;
            }

            auto mat_ids = ctx.prep->material_ids;
            for (auto &mid : mat_ids)
            {
                if (mid >= 0 && static_cast<size_t>(mid) < ctx.prep->zones.size())
                {
                    const auto &zd = ctx.prep->zones[mid];
                    std::string mat_key = zd.material_name.empty() ? zd.name : zd.material_name;
                    auto it = name_to_id.find(mat_key);
                    mid = static_cast<int16_t>(it != name_to_id.end() ? it->second : 0);
                }
                else
                {
                    mid = 0;
                }
            }
            ctx.material_ids = std::move(mat_ids);
            ctx.material_table = std::move(mat_table);
        }

        // ═══ 3. MPI Domain decomposition ═══

        static void compile_mpi_decomposition(CompileContext &ctx)
        {
            auto &s = ctx.spec;
            ctx.global_domain.Nx = ctx.Nx;
            ctx.global_domain.Ny = ctx.Ny;
            ctx.global_domain.Nz = ctx.Nz;
            ctx.global_domain.per_x = s.grid.per_x;
            ctx.global_domain.per_y = s.grid.per_y;
            ctx.global_domain.per_z = s.grid.per_z;
            ctx.use_mpi = false;

#ifdef OPENCAL_ENABLE_MPI
            {
                auto &mpi = communication::MpiGuard::instance();
                if (mpi.enabled())
                {
                    ctx.use_mpi = true;

                    // ── Read decomposition spec from YAML ────────────────────
                    domain::BlockDecompositionSpec bspec;
                    bspec.blocks = {mpi.size(), 1, 1}; // default: 1D along X
                    bspec.halo_radius = 1;
                    std::string assign_mode_str = "Greedy";
                    std::string pack_mode_str = "FullPdf";

                    if (ctx.root.object_view())
                    {
                        // Read Blocks array
                        if (auto dv = ctx.root.lookup("Domain.Decomposition.Blocks"))
                        {
                            if (auto arr = dv->array_view())
                            {
                                for (std::size_t i = 0; i < arr->size() && i < 3; ++i)
                                {
                                    auto child = dv->at(i);
                                    if (child)
                                        bspec.blocks[i] = static_cast<int>(
                                            core::get_val_or<int64_t>(child.value(),
                                                                      static_cast<int64_t>(bspec.blocks[i])));
                                }
                            }
                        }
                        if (auto dv = ctx.root.lookup("Domain.Decomposition.HaloRadius"))
                            bspec.halo_radius = core::get_val_or<int64_t>(dv.value(), int64_t(1));
                        assign_mode_str = core::get_val_or<std::string>(ctx.root,
                                                                        "Domain.Decomposition.AssignMode", std::string("Greedy"));
                        pack_mode_str = core::get_val_or<std::string>(ctx.root,
                                                                      "Execution.Communication.PdfMode", std::string("FullPdf"));
                    }

                    // Pass periodic flags so that block-level adjacency wraps
                    // for decomposed periodic axes (e.g., Poiseuille flow).
                    bspec.per_x = s.grid.per_x;
                    bspec.per_y = s.grid.per_y;
                    bspec.per_z = s.grid.per_z;

                    // 1. Generate blocks
                    auto forest = domain::DomainDecomposer::generate_uniform(
                        ctx.global_domain.Nx, ctx.global_domain.Ny, ctx.global_domain.Nz, bspec);

                    // 1a. Propagate the immutable global domain into BlockForest.
                    forest.set_global_grid(ctx.global_domain);

                    // 2. Create load balancer
                    using BalancerRegistry =
                        core::Registry<std::string,
                                       std::unique_ptr<decomposition::ILoadBalancer>>;
                    auto balancer = BalancerRegistry::instance().try_create(assign_mode_str);
                    if (!balancer)
                    {
                        OPENCAL_WARN("Unsupported AssignMode '", assign_mode_str,
                                     "'.  Falling back to GreedyBalancer.");
                        balancer = std::make_unique<decomposition::GreedyBalancer>();
                    }

                    auto rank_to_blocks = balancer->assign(forest, mpi.size(),
                                                           ctx.use_mpi ? &ctx.prep->flag_field : nullptr);

                    // 3. Build communication metadata
                    LatticeTag lattice_tag = ctx.model.primary_lattice();
                    ctx.all_mpi_blocks = communication::HaloTopologyBuilder::build(
                        forest, rank_to_blocks, lattice_tag);

                    // 4. Collect my blocks + build LocalDomain
                    for (auto &info : ctx.all_mpi_blocks)
                    {
                        if (info.owner_rank == mpi.rank())
                            ctx.local_domain.blocks.push_back(info);
                    }
                    ctx.local_domain.owner_rank = mpi.rank();

                    if (ctx.local_domain.blocks.empty())
                    {
                        OPENCAL_ERROR("MPI: rank ", mpi.rank(),
                                      " has no blocks assigned");
                    }
                    else
                    {
                        // 状态装配目前是“每 rank 一份”：下游只消费 blocks[0]。
                        // 多于一个块时其余的会静默消失，跑出一个缺块的场——
                        // 宁可在装配期硬失败。
                        ASSERT_ENSURE(
                            ctx.local_domain.blocks.size() == 1,
                            ConfigValidationFailed, "Execution.Blocks",
                            "rank " + std::to_string(mpi.rank()) + " owns " +
                                std::to_string(ctx.local_domain.blocks.size()) +
                                " blocks, but this build assembles exactly one block "
                                "per rank; reduce Execution.Blocks or run with at "
                                "least one rank per block");

                        ctx.my_block_info = ctx.local_domain.blocks[0];

                        auto bd = ctx.my_block_info.block;
                        core::Index local_Nx = bd.nx();
                        core::Index local_Ny = bd.ny();
                        core::Index local_Nz = bd.nz();
                        ctx.Nx = local_Nx;
                        ctx.Ny = local_Ny;
                        ctx.Nz = local_Nz;
                        ctx.num_nodes = local_Nx * local_Ny * local_Nz;

                        OPENCAL_INFO_ALL("MPI: rank ", mpi.rank(), "/", mpi.size(),
                                         " — block ", static_cast<long long>(ctx.my_block_info.block_id()),
                                         " local grid ", static_cast<long long>(local_Nx),
                                         "×", static_cast<long long>(local_Ny),
                                         "×", static_cast<long long>(local_Nz),
                                         " (global: ",
                                         static_cast<long long>(ctx.global_domain.Nx),
                                         "×", static_cast<long long>(ctx.global_domain.Ny),
                                         "×", static_cast<long long>(ctx.global_domain.Nz), ")");
                        OPENCAL_INFO_ALL("MPI: cross-rank halos: ",
                                         ctx.my_block_info.communication_halos.size(),
                                         " directions  (assign=", assign_mode_str,
                                         ", pack=", pack_mode_str, ")");
                    }
                }
            }
#endif // OPENCAL_ENABLE_MPI
        }

        // ═══ 4. MPI Local flag field + index lists ═══

        static void compile_mpi_local_data(CompileContext &ctx)
        {
            domain::FlagField local_flag_field(ctx.num_nodes);
            std::vector<int16_t> local_material_ids(ctx.num_nodes, 0);

            if (ctx.use_mpi)
            {
                // Construct BlockDomain from MpiBlockInfo — single source of truth
                // for all spatial topology (replaces the 6 manually extracted fields).
                domain::BlockDomain block = ctx.my_block_info.block;
                for (core::Index local_idx = 0; local_idx < ctx.num_nodes; ++local_idx)
                {
                    int gx, gy, gz;
                    bool in_global = block.local_to_global_wrapped(local_idx, ctx.global_domain, gx, gy, gz);

                    if (in_global)
                    {
                        core::Index global_idx = domain::BlockDomain::global_index(
                            gx, gy, gz, ctx.global_domain.Nx, ctx.global_domain.Ny);
                        local_flag_field.set_flag(local_idx, ctx.prep->flag_field.get_flag(global_idx));
                        local_material_ids[local_idx] = ctx.material_ids[global_idx];
                    }
                    else
                    {
                        local_flag_field.set_flag(local_idx, NodeFlag::SOLID_BOUNCE_BACK);
                        local_material_ids[local_idx] = 0; // Default material
                    }
                }
            }
            else
            {
                local_flag_field = ctx.prep->flag_field;
                local_material_ids = ctx.material_ids;
            }

            ctx.material_ids = std::move(local_material_ids);

            // ── Store physical FlagField for GridClassifier ──
            ctx.physical_flag_field = std::move(local_flag_field);

            // ── Build assembly base ──
            ctx.sim.use_mpi = ctx.use_mpi;
            ctx.sim.global_domain = ctx.global_domain;
            ctx.sim.mpi_blocks = std::move(ctx.all_mpi_blocks);
        }

        // ═══ 5. Assembly base ═══

        static void compile_assembly_base(CompileContext &ctx)
        {
            ctx.sim.material_ids = std::move(ctx.material_ids);
            ctx.sim.material_table = std::move(ctx.material_table);
            OPENCAL_INFO("Assembly base created.");
        }

    } // anonymous namespace

    // ============================================================================
    //  compile_case — orchestration
    // ============================================================================

    void compile_case(const Config &config,
                      IPhysicsModel &model,
                      SimulationAssembly &sim,
                      const std::string &output_dir)
    {
        CompileContext ctx{
            .spec = config,
            .model = model,
            .root = config.root,
            .output_dir = output_dir,
            .sim = sim};

        // The built-in boundary tables live in the library; this reference keeps
        // that translation unit linked so the tables are populated even when the
        // application does not include the aggregate header.
        boundaries::ensure_builtin_boundaries_linked();

        // Runtime thread selection must precede the first parallel region
        // (preprocessing already uses OpenMP).
        if (config.backend == BackendKind::CpuOmp)
        {
            backend::CpuOmp::set_threads(config.threads);
            OPENCAL_INFO("OpenMP threads: ", backend::CpuOmp::max_threads(),
                         config.threads > 0 ? "" : " (auto)");
        }

        // Grid, zones and node classification are shared by every
        // representation, so preprocessing always runs first.
        compile_preprocessing(ctx);
        compile_materials(ctx);

#ifdef OPENCAL_ENABLE_MPI
        if (config.representation != RepresentationKind::Pdf &&
            communication::MpiGuard::instance().enabled())
        {
            ASSERT_ENSURE(false, ConfigValidationFailed, "Representation",
                          "the moment representation does not support MPI yet");
        }
#endif

        // Spatial decomposition is a PDF-only capability today; moment runs
        // on the global grid.  Storage allocation is shared by both.
        if (config.representation == RepresentationKind::Pdf)
            compile_mpi_decomposition(ctx);
        compile_common_storage(ctx);

        // The driver is representation-agnostic: it advances whatever scheme
        // the registry returns.
        sim.driver = std::make_unique<pipeline::Driver>();

        // Every observer — user, representation, infrastructure — lands in one
        // collection; install() is the only place that touches the driver's
        // observer list.  Termination inputs are registered by their builders
        // directly on the driver.
        pipeline::Observation observations;

        pipeline::SchemeBuildContext build_ctx{
            .spec = config,
            .root = config.root,
            .model = model,
            .prep = *ctx.prep,
            .assembly = sim,
            .output_dir = output_dir,
            .compile = &ctx,
            .observations = observations};
        sim.scheme = pipeline::SchemeRegistry::instance().create(build_ctx);

        observations.install(*sim.driver);

        OPENCAL_INFO("Compilation complete: '", config.name, "'");
    }

} // namespace opencal
