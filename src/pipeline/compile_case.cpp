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
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/pipeline/pdf/mpi_halo_exchange.hpp>
#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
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

            compile_mpi_local_data(ctx);
            compile_assembly_base(ctx);

            const ModelDefinition definition = ctx.model.definition();

            // 每块各自实例化一次模型声明：存储、默认初值与模型初值都只对
            // 本地块有意义。共用一份会让第二块覆盖第一块。
            OPENCAL_INFO("Allocating model state...");
            for (std::size_t bi = 0; bi < sim.blocks.size(); ++bi)
            {
                ctx.select_block(bi);
                auto &blk = ctx.block();

                blk.model_blocks = pipeline::StateFactory::create(blk, definition);

                initialization::InitialFieldSet fields;
                fields.reset(blk.num_nodes(), /*write_all=*/1);
                ctx.model.initialize_default_state(s, fields);
                initialization::project_initial_fields(blk, fields, definition);

                ctx.model.initialize_fields(blk, blk.model_blocks, s,
                                            ctx.prep->zones, /*sdf*/ nullptr);
            }

            if (s.representation == RepresentationKind::Pdf)
                initialization::apply_initial_conditions(sim, s, *ctx.prep,
                                                         definition);

            ctx.select_block(0);
            OPENCAL_INFO("Storage allocated: ",
                         sim.blocks.empty() ? 0
                                            : sim.blocks.front().distributions.size(),
                         " distribution(s) per block, ", sim.blocks.size(),
                         " local block(s)");
        }

        /// 声明为 Periodic 的 zone 只能落在启用了全局周期的面/体上。
        ///
        /// 非周期面上的节点会被 owned 掩码排除，而 Periodic 条件本身不写
        /// 下一层；若这种节点还存在，用作压力出口 donor 时会读到从未写入
        /// 的旧值，所以矛盾的配置必须在装配期拒绝。
        static void validate_periodic_zones(const CompileContext &ctx)
        {
            const auto &grid = ctx.global_domain;
            const domain::GridGeometry grid_geometry(grid);
            const int dims[3] = {grid_geometry.dims().x, grid_geometry.dims().y,
                                 grid_geometry.dims().z};
            const bool periodic[3] = {grid_geometry.periodic(0), grid_geometry.periodic(1),
                                      dims[2] > 1 && grid_geometry.periodic(2)};
            static const char *const axis_names[3] = {"x", "y", "z"};

            for (const auto &zd : ctx.prep->zones)
            {
                if (zd.boundary_kind.empty() || !zd.indicator)
                    continue;
                BoundaryKind kind;
                try
                {
                    kind = boundaries::parse_boundary_kind(zd.boundary_kind);
                }
                catch (const std::invalid_argument &)
                {
                    continue;
                }
                if (kind != BoundaryKind::Periodic)
                    continue;

                for (int axis = 0; axis < 3; ++axis)
                {
                    if (periodic[axis] || dims[axis] <= 1)
                        continue;
                    bool hits_boundary_face = false;
                    const int sides[2] = {0, dims[axis] - 1};
                    for (const int side : sides)
                    {
                        for (int outer = 0;
                             outer < dims[(axis + 2) % 3] && !hits_boundary_face;
                             ++outer)
                        {
                            for (int inner = 0;
                                 inner < dims[(axis + 1) % 3];
                                 ++inner)
                            {
                                int gx = 0, gy = 0, gz = 0;
                                if (axis == 0)
                                {
                                    gx = side;
                                    gy = inner;
                                    gz = outer;
                                }
                                else if (axis == 1)
                                {
                                    gy = side;
                                    gz = inner;
                                    gx = outer;
                                }
                                else
                                {
                                    gz = side;
                                    gx = inner;
                                    gy = outer;
                                }
                                const core::Vector<core::real_t, 3> p{
                                    grid.domain_min[0] +
                                        static_cast<core::real_t>(gx) * grid.dx[0],
                                    grid.domain_min[1] +
                                        static_cast<core::real_t>(gy) * grid.dx[1],
                                    grid.domain_min[2] +
                                        static_cast<core::real_t>(gz) * grid.dx[2]};
                                if (zd.indicator->is_inside(p))
                                {
                                    hits_boundary_face = true;
                                    break;
                                }
                            }
                        }
                        if (hits_boundary_face)
                            break;
                    }
                    ASSERT_ENSURE(
                        !hits_boundary_face, ConfigValidationFailed,
                        "Zones.boundary",
                        "zone '" + zd.name +
                            "' uses boundary Periodic on the " +
                            axis_names[axis] +
                            " face, but Domain.Periodic does not enable " +
                            axis_names[axis] +
                            "; enable that axis or remove the Periodic zone");
                }
            }
        }

        // ═══ 1. Preprocessing ═══

        static void compile_preprocessing(CompileContext &ctx)
        {
            auto &s = ctx.spec;
            const domain::GridGeometry configured_grid(s.grid);
            ctx.global_Nx = configured_grid.dims().x;
            ctx.global_Ny = configured_grid.dims().y;
            ctx.global_Nz = configured_grid.dims().z;

            // 全局域描述在分解之前就定稿：坐标类观测器（PointProbe/LineProbe/
            // FlowRate/MassFlowRate）与输出元数据在两种表示下都按它换算全局
            // 格点；分解只决定本地块，不改变这里的全局尺寸与周期。
            ctx.global_domain = s.grid;
            ctx.global_domain.Nx = ctx.global_Nx;
            ctx.global_domain.Ny = ctx.global_Ny;
            ctx.global_domain.Nz = ctx.global_Nz;

            OPENCAL_INFO("Compiling '", s.name, "': ",
                         static_cast<long long>(ctx.global_Nx), "x",
                         static_cast<long long>(ctx.global_Ny), "x",
                         static_cast<long long>(ctx.global_Nz));

            preprocessing::PreprocessingPipeline pp;
            pp.set_domain(ctx.global_Nx, ctx.global_Ny, ctx.global_Nz,
                          s.grid.domain_min, s.grid.dx);
            if (auto zv = ctx.root.subobj("Zones"))
                add_zones_to_pipeline(pp, *zv, s.backend, s.grid.dx[0]);
            preprocessing::PreprocessingResult metadata;
            metadata.zones = pp.describe_zones();
            ctx.prep = std::move(metadata);
            validate_periodic_zones(ctx);

            OPENCAL_INFO("Preprocessing: ", ctx.prep->zones.size(),
                         " zone(s) described for per-block voxelization");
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

                        const cfg::View material_view(*mat_obj_ptr);
                        if (auto model_view = material_view.subobj("viscosity_model"))
                        {
                            const std::string model_type =
                                core::get_val_or<std::string>(*model_view, "type", "");
                            ASSERT_ENSURE(!model_type.empty(), ConfigValidationFailed,
                                          "Materials." + mat_name + ".viscosity_model.type",
                                          "viscosity_model requires a non-empty 'type'");
                            auto property = dynamics::material_property_registry().try_create(
                                model_type, *model_view);
                            ASSERT_ENSURE(property != nullptr, ConfigValidationFailed,
                                          "Materials." + mat_name + ".viscosity_model.type",
                                          "unknown viscosity_model type '" + model_type + "'");
                            m.viscosity_property =
                                std::shared_ptr<const dynamics::IMaterialProperty>(
                                    std::move(property));
                            OPENCAL_INFO("Material: '", mat_name, "' viscosity model '", model_type,
                                         "' registered");
                        }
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

            ctx.zone_material_ids.assign(ctx.prep->zones.size(), int16_t{0});
            for (size_t zi = 0; zi < ctx.prep->zones.size(); ++zi)
            {
                const auto &zd = ctx.prep->zones[zi];
                std::string mat_key = zd.material_name.empty() ? zd.name : zd.material_name;
                auto it = name_to_id.find(mat_key);
                ctx.zone_material_ids[zi] =
                    static_cast<int16_t>(it != name_to_id.end() ? it->second : 0);
            }
            ctx.material_table = std::move(mat_table);
        }

        // ═══ 3. MPI Domain decomposition ═══

        static void compile_mpi_decomposition(CompileContext &ctx)
        {
            auto &s = ctx.spec;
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

                    // 分解只依赖网格规格与块布局：体素化后的流体节点数
                    // 尚未产生，这里使用均匀块权重，避免分解反过来依赖
                    // 几何/标志结果而被迫排在预处理之后。
                    const decomposition::BlockWeights block_weights{};
                    auto rank_to_blocks =
                        balancer->assign(forest, mpi.size(), block_weights);

                    std::unordered_map<core::Index, core::Index> weight_of;
                    for (std::size_t i = 0; i < forest.blocks().size(); ++i)
                        weight_of[forest.blocks()[i]->block_id()] =
                            block_weights.empty() ? core::Index(1)
                                                  : block_weights[i];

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

                    // 没有块的 rank 装不出观测器，采样时也不会进入集合通信：
                    // 它会让其余 rank 在第一次观测归约处永久等待。用一次
                    // 全局与归约在装配阶段统一拒绝这种分解。
                    const bool all_ranks_have_blocks =
                        communication::global_land(
                            !ctx.local_domain.blocks.empty());
                    ASSERT_ENSURE(all_ranks_have_blocks, ConfigValidationFailed,
                                  "Domain.Decomposition.Blocks",
                                  "the decomposition assigned no block to at "
                                  "least one rank; every rank must own at "
                                  "least one block");

                    if (ctx.local_domain.blocks.empty())
                    {
                        OPENCAL_ERROR("MPI: rank ", mpi.rank(),
                                      " has no blocks assigned");
                    }
                    else
                    {
                        // 一个 rank 拥有多少块由分解决定，块数不再与 rank 数
                        // 绑定。这里只做日志与总量核对，装配在下一阶段逐块
                        // 建状态。
                        OPENCAL_INFO_ALL("MPI: rank ", mpi.rank(), "/", mpi.size(),
                                         " owns ", ctx.local_domain.blocks.size(),
                                         " block(s) (global: ",
                                         static_cast<long long>(ctx.global_domain.Nx),
                                         "×", static_cast<long long>(ctx.global_domain.Ny),
                                         "×", static_cast<long long>(ctx.global_domain.Nz), ")");
                        for (const auto &info : ctx.local_domain.blocks)
                        {
                            auto bd = info.block;
                            // 权重与 balancer 同源：日志直接取分配时用的那份，
                            // 而不是在这里重算一遍。
                            const core::Index weight =
                                weight_of.at(info.block_id());
                            OPENCAL_INFO_ALL("MPI: rank ", mpi.rank(), " block ",
                                             static_cast<long long>(info.block_id()),
                                             " weight ",
                                             static_cast<long long>(weight),
                                             " local grid ",
                                             static_cast<long long>(bd.nx()), "×",
                                             static_cast<long long>(bd.ny()), "×",
                                             static_cast<long long>(bd.nz()),
                                             "  cross-rank halos: ",
                                             info.communication_halos.size(),
                                             " directions");
                        }
                        const std::string pack_label =
                            s.representation == RepresentationKind::Pdf
                                ? pack_mode_str
                                : std::string("Moment");
                        OPENCAL_INFO_ALL("MPI: block assignment=", assign_mode_str,
                                         ", pack=", pack_label);
                    }
                }
            }
#endif // OPENCAL_ENABLE_MPI
        }

        // ═══ 4. 逐块的物理标志场与材质编号 ═══

        static void compile_mpi_local_data(CompileContext &ctx)
        {
            auto &sim = ctx.sim;
            const auto &s = ctx.spec;

            sim.blocks.clear();
            sim.blocks.reserve(ctx.use_mpi ? ctx.local_domain.blocks.size() : 1u);
            const domain::GridGeometry global_geometry(ctx.global_domain);

            auto add_block = [&](const communication::MpiBlockInfo *info)
                -> SimulationAssembly::BlockState & {
                auto &blk = sim.blocks.emplace_back();
                if (info)
                {
                    ASSERT_ENSURE(info->block.per_x() == global_geometry.periodic(0) &&
                                      info->block.per_y() == global_geometry.periodic(1) &&
                                      info->block.per_z() == global_geometry.periodic(2),
                                  ConfigValidationFailed, "Domain.Decomposition",
                                  "decomposed block periodicity disagrees with the global domain");
                    blk.info = *info;
                    blk.distributed = true;
                    blk.nx = info->block.nx();
                    blk.ny = info->block.ny();
                    blk.nz = info->block.nz();
                    // 分解过的轴按块边界处理，未分解的轴沿用块元数据中的周期口径。
                    blk.per_x = info->block.halo_x() > 0 ? false : info->block.per_x();
                    blk.per_y = info->block.halo_y() > 0 ? false : info->block.per_y();
                    blk.per_z = info->block.halo_z() > 0 ? false : info->block.per_z();
                }
                else
                {
                    blk.nx = global_geometry.dims().x;
                    blk.ny = global_geometry.dims().y;
                    blk.nz = global_geometry.dims().z;
                    blk.per_x = global_geometry.periodic(0);
                    blk.per_y = global_geometry.periodic(1);
                    blk.per_z = global_geometry.periodic(2);
                }
                return blk;
            };

            auto preprocess_into_block = [&](SimulationAssembly::BlockState &blk)
            {
                auto preprocessed = preprocessing::preprocess_block(
                    ctx.prep->zones, ctx.zone_material_ids, blk.domain(), ctx.global_domain);
                blk.flag_field =
                    std::make_shared<domain::FlagField>(std::move(preprocessed.flag_field));
                blk.material_ids = std::move(preprocessed.material_ids);
                blk.solid = std::move(preprocessed.solid);
            };

            if (ctx.use_mpi)
            {
                for (const auto &info : ctx.local_domain.blocks)
                {
                    auto &blk = add_block(&info);
                    preprocess_into_block(blk);
                }
            }
            else
            {
                auto &blk = add_block(nullptr);
                preprocess_into_block(blk);
            }

            // ── Build assembly base ──
            sim.use_mpi = ctx.use_mpi;
            sim.global_domain = ctx.global_domain;
            sim.mpi_blocks = std::move(ctx.all_mpi_blocks);
        }

        // ═══ 5. Assembly base ═══

        static void compile_assembly_base(CompileContext &ctx)
        {
            ctx.sim.material_table = std::move(ctx.material_table);
            ctx.sim.material_properties = build_material_property_table(ctx.sim.material_table);
            // 材质表与物性表是全局的、块之间共享；块只持有材质编号数组。
            for (auto &blk : ctx.sim.blocks)
            {
                blk.material_table = &ctx.sim.material_table;
                blk.material_properties = &ctx.sim.material_properties;
            }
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

        // Both representations run over the decomposed block set: PDF exchanges
        // distributions and the moment scheme exchanges the post-collision
        // moments, but both consume the same local block metadata.  Without an
        // MPI environment the step is a no-op and one global block is built.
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

        // 装配一致性必须在观测器交给 driver 之前定稿：任一 rank 缺块、缺
        // 宏观视图或安装集合不同，都会让它在采样时本地返回、跳过集合通信。
        observations.validate_collective(sim);
        observations.install(*sim.driver);

        OPENCAL_INFO("Compilation complete: '", config.name, "'");
    }

} // namespace opencal
