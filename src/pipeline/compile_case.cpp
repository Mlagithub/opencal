// ============================================================================
//  compile_case.cpp — cold-path construction of a SimulationAssembly
// ============================================================================
//
//  This file owns every compile phase.  `Simulation::compile()` just creates
//  the assembly and delegates here, so adding an algorithm, a model or a
//  boundary never grows the facade.

#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/boundaries/register_builtins.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/decomposition/greedy_balancer.hpp>
#include <OpenCAL/decomposition/load_balancer.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/observers/force_coefficients.hpp>
#include <OpenCAL/observers/momentum_exchange_force.hpp>
#include <OpenCAL/observers/performance_observer.hpp>
#include <OpenCAL/observers/statistics_convergence_monitor.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/local_domain.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>
#include <OpenCAL/pipeline/pdf/mpi_halo_exchange.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>
#include <OpenCAL/preprocessing/stl_parser.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/cuda_device_buffer.hpp>
#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/backend/gpu_sweep.hpp>
#include <OpenCAL/backend/gpu_sweep_boundary.hpp>
#endif

#include <paramweave/parameter.h>

#include <optional>
#include <unordered_map>

#include "compile_case.hpp"
#include "compile_context.hpp"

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
                                      cfg::View zones_view, BackendKind backend, core::real_t dx)
    {
        auto arr = zones_view.array_view();
        if (!arr)
            return;
        for (size_t i = 0; i < arr->size(); ++i)
        {
            auto zv = zones_view.at(i);
            if (!zv)
                continue;
            const cfg::View zone = zv.value();
            const std::string name =
                paramweave::get_if_present<paramweave::ZonesAnyNameKey>(zone).value_or(
                    std::string{});
            const std::string bk =
                paramweave::get_if_present<paramweave::ZonesAnyBoundaryKey>(zone).value_or(
                    std::string{});
            NodeFlag flag = map_boundary_kind_to_flag(bk);
            if (flag == NodeFlag::FLUID && !bk.empty())
            {
                OPENCAL_ERROR("add_zones_to_pipeline: unknown boundary kind '", bk, "' for zone '",
                              name, "'");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Zones.Boundary",
                              "Unknown boundary kind: " + bk);
            }

            const core::Vector<core::real_t, 3> vel = core::Vector<core::real_t, 3>::from_config(
                paramweave::get_or_default<paramweave::ZonesAnyVelocityKey>(zone));
            const core::real_t density = static_cast<core::real_t>(
                paramweave::get_or_default<paramweave::ZonesAnyDensityKey>(zone));
            const double temperature =
                paramweave::get_or_default<paramweave::ZonesAnyTemperatureKey>(zone);
            const int wall_dir =
                static_cast<int>(paramweave::get_or_default<paramweave::ZonesAnyWallDirKey>(zone));
            const int wall_axis =
                static_cast<int>(paramweave::get_or_default<paramweave::ZonesAnyWallAxisKey>(zone));
            const std::string material_name =
                paramweave::get_or_default<paramweave::ZonesAnyMaterialKey>(zone);

            // 入口速度剖面：在配置边界一次性校验，设备后端没有逐节点入口，
            // 静默忽略会让“抛物入口”算成均匀入口。
            preprocessing::InletProfile profile;
            if (paramweave::get_if_present<paramweave::ZonesAnyProfileKey>(zone))
            {
                profile.kind = paramweave::get_or_default<paramweave::ZonesAnyProfileKindKey>(zone);
                profile.axis = static_cast<int>(
                    paramweave::get_or_default<paramweave::ZonesAnyProfileAxisKey>(zone));
                profile.ramp_steps = static_cast<int>(
                    paramweave::get_or_default<paramweave::ZonesAnyProfileRampStepsKey>(zone));
            }
            if (!profile.kind.empty())
            {
                ASSERT_ENSURE(profile.kind == "parabolic", ConfigValidationFailed, "Zones.profile",
                              "zone '" + name + "' has unknown inlet profile '" + profile.kind +
                                  "'");
                ASSERT_ENSURE(profile.axis >= 0 && profile.axis <= 2, ConfigValidationFailed,
                              "Zones.profile",
                              "zone '" + name + "' profile axis must be 0, 1 or 2");
            }
            if (!profile.kind.empty() || profile.ramp_steps > 0)
            {
                ASSERT_ENSURE(
                    backend != BackendKind::Cuda, ConfigValidationFailed, "Zones.profile",
                    "zone '" + name +
                        "' prescribes an inlet velocity profile, "
                        "which the device backend does not implement; use CpuSerial/CpuOmp");
            }

            if (!paramweave::get_if_present<paramweave::ZonesAnyGeometryKey>(zone))
                continue;
            const auto gt = paramweave::get_if_present<paramweave::ZonesAnyGeometryTypeKey>(zone);
            if (!gt)
                continue;
            std::shared_ptr<preprocessing::IGeometryIndicator> ind;
            if (*gt == "Box")
            {
                auto min_cfg = paramweave::get_if_present<paramweave::ZonesAnyGeometryMinKey>(zone);
                auto max_cfg = paramweave::get_if_present<paramweave::ZonesAnyGeometryMaxKey>(zone);
                if (!min_cfg || !max_cfg)
                    continue;
                ind = std::make_shared<preprocessing::BoxIndicator>(
                    core::Vector<core::real_t, 3>::from_config(*min_cfg),
                    core::Vector<core::real_t, 3>::from_config(*max_cfg));
            }
            else if (*gt == "Plane")
            {
                auto origin_cfg =
                    paramweave::get_if_present<paramweave::ZonesAnyGeometryOriginKey>(zone);
                auto normal_cfg =
                    paramweave::get_if_present<paramweave::ZonesAnyGeometryNormalKey>(zone);
                if (!origin_cfg || !normal_cfg)
                    continue;
                ind = std::make_shared<preprocessing::PlaneIndicator>(
                    core::Vector<core::real_t, 3>::from_config(*origin_cfg),
                    core::Vector<core::real_t, 3>::from_config(*normal_cfg));
            }
            else if (*gt == "Cylinder")
            {
                const auto c = core::Vector<core::real_t, 3>::from_config(
                    paramweave::get_if_present<paramweave::ZonesAnyGeometryCenterKey>(zone)
                        .value_or(std::vector<double>{}));
                const core::real_t r = static_cast<core::real_t>(
                    paramweave::get_if_present<paramweave::ZonesAnyGeometryRadiusKey>(zone)
                        .value_or(0.0));
                const int ax = axis_index(
                    paramweave::get_or_default<paramweave::ZonesAnyGeometryAxisKey>(zone));
                const core::real_t h = static_cast<core::real_t>(
                    paramweave::get_if_present<paramweave::ZonesAnyGeometryHeightKey>(zone)
                        .value_or(0.0));
                ind = std::make_shared<preprocessing::CylinderIndicator>(c, r, ax, h);
            }
            else if (*gt == "Sphere")
            {
                const auto c = core::Vector<core::real_t, 3>::from_config(
                    paramweave::get_if_present<paramweave::ZonesAnyGeometryCenterKey>(zone)
                        .value_or(std::vector<double>{}));
                const core::real_t r = static_cast<core::real_t>(
                    paramweave::get_if_present<paramweave::ZonesAnyGeometryRadiusKey>(zone)
                        .value_or(0.0));
                ind = std::make_shared<preprocessing::SphereIndicator>(c, r);
            }
            else if (*gt == "STL")
            {
                const std::string file =
                    paramweave::get_if_present<paramweave::ZonesAnyGeometryFileKey>(zone).value_or(
                        std::string{});
                ASSERT_ENSURE(!file.empty(), ConfigValidationFailed, "Zones.geometry.file",
                              "zone '" + name + "' uses geometry type STL but names no file");
                auto stl = preprocessing::STLParser::parse_binary(file);
                ASSERT_ENSURE(!stl.triangles.empty(), ConfigValidationFailed, "Zones.geometry.file",
                              "zone '" + name + "' STL '" + file + "' contains no triangles");
                const auto offset = core::Vector<core::real_t, 3>::from_config(
                    paramweave::get_or_default<paramweave::ZonesAnyGeometryTranslateKey>(zone));
                if (offset[0] != 0.0f || offset[1] != 0.0f || offset[2] != 0.0f)
                    preprocessing::translate(stl, offset);
                // 半格厚的外壳：机翼、尾翼厚度常常小于一个格子，只按内部
                // 判据会把它们整个丢掉，外流场就只剩机身。
                ind = std::make_shared<preprocessing::MeshIndicator>(stl.triangles, 0.5f * dx);
            }
            if (ind)
                pp.add_zone(name, std::move(ind), flag, bk, vel, density, wall_dir, wall_axis,
                            temperature, material_name, profile);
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

                ctx.model.initialize_fields(blk, blk.model_blocks, s, ctx.prep->zones,
                                            /*sdf*/ nullptr);
            }

            if (s.representation == RepresentationKind::Pdf)
                initialization::apply_initial_conditions(sim, s, *ctx.prep, definition);

            ctx.select_block(0);
            OPENCAL_INFO("Storage allocated: ",
                         sim.blocks.empty() ? 0 : sim.blocks.front().distributions.size(),
                         " distribution(s) per block, ", sim.blocks.size(), " local block(s)");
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
                        for (int outer = 0; outer < dims[(axis + 2) % 3] && !hits_boundary_face;
                             ++outer)
                        {
                            for (int inner = 0; inner < dims[(axis + 1) % 3]; ++inner)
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
                                    grid.domain_min[0] + static_cast<core::real_t>(gx) * grid.dx[0],
                                    grid.domain_min[1] + static_cast<core::real_t>(gy) * grid.dx[1],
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
                        !hits_boundary_face, ConfigValidationFailed, "Zones.boundary",
                        "zone '" + zd.name + "' uses boundary Periodic on the " + axis_names[axis] +
                            " face, but Domain.Periodic does not enable " + axis_names[axis] +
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

            OPENCAL_INFO("Compiling '", s.name, "': ", static_cast<long long>(ctx.global_Nx), "x",
                         static_cast<long long>(ctx.global_Ny), "x",
                         static_cast<long long>(ctx.global_Nz));

            preprocessing::PreprocessingPipeline pp;
            pp.set_domain(ctx.global_Nx, ctx.global_Ny, ctx.global_Nz, s.grid.domain_min,
                          s.grid.dx);
            if (auto zv = paramweave::get_if_present<paramweave::ZonesKey>(ctx.root))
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

            if (auto mat_section = paramweave::get_if_present<paramweave::MaterialsKey>(ctx.root))
            {
                auto obj_res = mat_section->object_view();
                if (obj_res && *obj_res)
                {
                    for (const auto &[mat_name, mat_val] : (*obj_res)->props)
                    {
                        if (mat_name.empty() || name_to_id.count(mat_name))
                            continue;
                        auto mat_obj_ptr =
                            std::get_if<std::shared_ptr<const cfg::Object>>(&mat_val);
                        if (!mat_obj_ptr || !*mat_obj_ptr)
                            continue;
                        Material m;
                        m.name = mat_name;
                        const cfg::View material_view(*mat_obj_ptr);
                        if (auto value =
                                paramweave::get_if_present<paramweave::MaterialsAnyTemperatureKey>(
                                    material_view))
                            m.temperature = static_cast<core::real_t>(*value);
                        if (auto value =
                                paramweave::get_if_present<paramweave::MaterialsAnyViscosityKey>(
                                    material_view))
                            m.viscosity = static_cast<core::real_t>(*value);
                        if (auto value =
                                paramweave::get_if_present<paramweave::MaterialsAnyDensityKey>(
                                    material_view))
                            m.density = static_cast<core::real_t>(*value);
                        if (auto value = paramweave::get_if_present<
                                paramweave::MaterialsAnyThermalDiffusivityKey>(material_view))
                            m.thermal_diffusivity = static_cast<core::real_t>(*value);
                        if (auto value =
                                paramweave::get_if_present<paramweave::MaterialsAnyPhaseValueKey>(
                                    material_view))
                            m.phase_value = static_cast<core::real_t>(*value);
                        if (auto value =
                                paramweave::get_if_present<paramweave::MaterialsAnyContactAngleKey>(
                                    material_view))
                            m.contact_angle = static_cast<core::real_t>(*value);

                        if (auto model_view = paramweave::get_if_present<
                                paramweave::MaterialsAnyViscosityModelKey>(material_view))
                        {
                            const std::string model_type =
                                paramweave::get_if_present<
                                    paramweave::MaterialsAnyViscosityModelTypeKey>(material_view)
                                    .value_or(std::string{});
                            ASSERT_ENSURE(!model_type.empty(), ConfigValidationFailed,
                                          "Materials." + mat_name + ".viscosity_model.type",
                                          "viscosity_model requires a non-empty 'type'");
                            auto property = dynamics::material_property_registry().try_create(
                                model_type, material_view);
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

        static bool parse_refinement_spec(CompileContext &ctx, domain::RefinementSpec &out)
        {
            if (!ctx.root.lookup(paramweave::DomainRefinementKey::path))
                return false;
            auto min_cfg = paramweave::get_if_present<paramweave::DomainRefinementMinKey>(ctx.root);
            auto max_cfg = paramweave::get_if_present<paramweave::DomainRefinementMaxKey>(ctx.root);
            if (!min_cfg || !max_cfg)
                return false;
            ASSERT_ENSURE(ctx.spec.representation == RepresentationKind::Moment,
                          ConfigValidationFailed, "Domain.Refinement",
                          "static two-level refinement is supported for the Moment representation "
                          "only");
            ASSERT_ENSURE(ctx.spec.backend != BackendKind::Cuda, ConfigValidationFailed,
                          "Domain.Refinement",
                          "static two-level refinement is not available on the Cuda backend");
            ASSERT_ENSURE(ctx.model.definition().blocks.size() == 1, ConfigValidationFailed,
                          "Domain.Refinement",
                          "static two-level refinement supports single-distribution models only");
            ASSERT_ENSURE(!ctx.spec.checkpoint.enabled && !ctx.spec.checkpoint.restart,
                          ConfigValidationFailed, "Domain.Refinement",
                          "periodic checkpointing and restart are not supported for static "
                          "two-level refinement yet");
            // Open and moving boundaries are not coupled to the static hierarchy
            // yet: accepting them would silently produce a solution that differs
            // from the uniform grid, so reject the combination before any block
            // is allocated.  Only a uniform constant body force (Physics.BodyForce)
            // is validated: each level receives the lattice-unit force matching
            // its spacing, covered by the constant-force equivalence regression
            // test.  Model-specific couplings generate spatially varying forces
            // or extra scalar fields and are not validated with refinement.
            ASSERT_ENSURE(ctx.model.coupling_specs().empty(), ConfigValidationFailed,
                          "Domain.Refinement",
                          "model couplings (non-uniform forces or extra scalar fields) are not "
                          "supported with static two-level refinement; only the uniform "
                          "Physics.BodyForce is validated");
            ASSERT_ENSURE(ctx.prep.has_value(), ConfigValidationFailed, "Domain.Refinement",
                          "preprocessing metadata is required to validate boundaries");
            for (const auto &zd : ctx.prep->zones)
            {
                if (zd.boundary_kind.empty())
                    continue;
                BoundaryKind kind;
                try
                {
                    kind = boundaries::parse_boundary_kind(zd.boundary_kind);
                }
                catch (const std::invalid_argument &)
                {
                    ASSERT_ENSURE(false, ConfigValidationFailed, "Domain.Refinement",
                                  "unknown boundary '" + zd.boundary_kind + "' on zone '" +
                                      zd.name + "' with static two-level refinement");
                }
                const bool supported =
                    kind == BoundaryKind::BounceBack || kind == BoundaryKind::Periodic;
                ASSERT_ENSURE(supported, ConfigValidationFailed, "Domain.Refinement",
                              "static two-level refinement does not support boundary '" +
                                  zd.boundary_kind + "' on zone '" + zd.name +
                                  "'; only BounceBack and Periodic are validated");
            }
            const auto min_v = core::Vector<core::real_t, 3>::from_config(*min_cfg);
            const auto max_v = core::Vector<core::real_t, 3>::from_config(*max_cfg);
            const int ratio = static_cast<int>(
                paramweave::get_or_default<paramweave::DomainRefinementRatioKey>(ctx.root));
            ASSERT_ENSURE(ratio == 2, ConfigValidationFailed, "Domain.Refinement.Ratio",
                          "only refinement ratio 2 is supported");

            const auto &grid = ctx.global_domain;
            for (int axis = 0; axis < 3; ++axis)
            {
                if (grid.Nx == 1 && axis == 0)
                {
                    out.coarse_min[axis] = 0;
                    out.coarse_max[axis] = 1;
                    continue;
                }
                const core::Index extent = axis == 0 ? grid.Nx : axis == 1 ? grid.Ny : grid.Nz;
                if (extent <= 1)
                {
                    out.coarse_min[axis] = 0;
                    out.coarse_max[axis] = 1;
                    continue;
                }
                const double spacing = static_cast<double>(grid.dx[axis]);
                const double origin = static_cast<double>(grid.domain_min[axis]);
                const double lower = (static_cast<double>(min_v[axis]) - origin) / spacing;
                const double upper = (static_cast<double>(max_v[axis]) - origin) / spacing;
                const int coarse_lower = static_cast<int>(std::llround(lower));
                const int coarse_upper = static_cast<int>(std::llround(upper));
                ASSERT_ENSURE(std::abs(lower - static_cast<double>(coarse_lower)) < 1e-3 &&
                                  std::abs(upper - static_cast<double>(coarse_upper)) < 1e-3,
                              ConfigValidationFailed, "Domain.Refinement",
                              "refinement box must align with the base grid lines on every axis");
                ASSERT_ENSURE(coarse_lower >= 0 && coarse_upper <= static_cast<int>(extent) &&
                                  coarse_lower < coarse_upper,
                              ConfigValidationFailed, "Domain.Refinement",
                              "refinement box must be a non-empty region inside the domain");
                out.coarse_min[axis] = coarse_lower;
                out.coarse_max[axis] = coarse_upper;
            }

            const auto coefficients = ctx.model.transport(ctx.spec);
            ASSERT_ENSURE(coefficients.has_value(), ConfigValidationFailed, "Domain.Refinement",
                          "the model does not expose transport coefficients for refinement");
            const double tau_coarse = static_cast<double>(coefficients->tau());
            const double tau_fine = 0.5 + 2.0 * (tau_coarse - 0.5);
            ASSERT_ENSURE(tau_coarse > 0.5 && tau_coarse < 2.0 && tau_fine > 0.5 && tau_fine < 2.0,
                          ConfigValidationFailed, "Domain.Refinement",
                          "refined relaxation time is outside the stable range (0.5, 2)");
            ctx.fine_omega = static_cast<core::real_t>(1.0 / tau_fine);
            out.enabled = true;
            out.ratio = ratio;
            return true;
        }

        static decomposition::BlockWeights compute_block_weights(CompileContext &ctx,
                                                                 const domain::BlockForest &forest,
                                                                 const GridSpec &global_grid)
        {
            decomposition::BlockWeights weights;
            weights.reserve(forest.blocks().size());
            for (const auto &block : forest.blocks())
            {
                const double fluid_fraction =
                    preprocessing::estimate_fluid_fraction(ctx.prep->zones, *block, global_grid);
                const auto inner_nodes = static_cast<core::Index>(block->num_inner_nodes());
                const auto weighted = static_cast<core::Index>(
                    static_cast<double>(inner_nodes) * fluid_fraction + 0.5);
                weights.push_back(weighted > 0 ? weighted : core::Index(1));
            }
            return weights;
        }

        static std::vector<std::vector<core::Index>> assign_level_blocks(
            const domain::BlockForest &forest, int level, int ranks,
            const decomposition::ILoadBalancer &balancer,
            const decomposition::BlockWeights &weights)
        {
            domain::BlockForest level_forest;
            std::vector<core::Index> ids;
            decomposition::BlockWeights level_weights;
            for (std::size_t i = 0; i < forest.blocks().size(); ++i)
            {
                if (forest.blocks()[i]->level() != level)
                    continue;
                level_forest.add_block(forest.blocks()[i]);
                ids.push_back(forest.blocks()[i]->block_id());
                level_weights.push_back(weights[i]);
            }
            std::vector<std::vector<core::Index>> assignment =
                balancer.assign(level_forest, ranks, level_weights);
            bool has_empty = false;
            for (int rank = 0; rank < ranks; ++rank)
                if (assignment[static_cast<std::size_t>(rank)].empty())
                    has_empty = true;
            if (has_empty)
            {
                // Every rank must own at least one block of each level so both
                // level schemes have local work and participate in collectives.
                assignment.assign(static_cast<std::size_t>(ranks), {});
                for (std::size_t i = 0; i < ids.size(); ++i)
                    assignment[i % static_cast<std::size_t>(ranks)].push_back(ids[i]);
            }
            return assignment;
        }

        static void compile_mpi_decomposition(CompileContext &ctx)
        {
            auto &s = ctx.spec;
            ctx.use_mpi = false;

            domain::RefinementSpec refinement;
            const bool has_refinement = parse_refinement_spec(ctx, refinement);
            ctx.refinement_enabled = has_refinement;
            ctx.use_explicit_blocks = has_refinement;
            if (has_refinement)
                ctx.refinement_ratio = refinement.ratio;

            // ── Read decomposition spec from YAML ────────────────────
            domain::BlockDecompositionSpec bspec;
            bspec.halo_radius = 1;
            std::string assign_mode_str = "Greedy";
            std::string pack_mode_str = "FullPdf";
            if (ctx.root.object_view())
            {
                const auto blocks_cfg =
                    paramweave::get_or_default<paramweave::DomainDecompositionBlocksKey>(ctx.root);
                for (std::size_t i = 0; i < blocks_cfg.size() && i < 3; ++i)
                    bspec.blocks[i] = static_cast<int>(blocks_cfg[i]);
                bspec.halo_radius = static_cast<core::Index>(
                    paramweave::get_or_default<paramweave::DomainDecompositionHaloradiusKey>(
                        ctx.root));
                assign_mode_str =
                    paramweave::get_or_default<paramweave::DomainDecompositionAssignmodeKey>(
                        ctx.root);
                pack_mode_str =
                    paramweave::get_or_default<paramweave::ExecutionCommunicationPdfmodeKey>(
                        ctx.root);
            }
            bspec.per_x = s.grid.per_x;
            bspec.per_y = s.grid.per_y;
            bspec.per_z = s.grid.per_z;

#ifdef OPENCAL_ENABLE_MPI
            auto &mpi = communication::MpiGuard::instance();
            const bool mpi_active = mpi.enabled();
            const int mpi_rank = mpi_active ? mpi.rank() : 0;
            const int mpi_size = mpi_active ? mpi.size() : 1;
#else
            const bool mpi_active = false;
            const int mpi_rank = 0;
            const int mpi_size = 1;
#endif

            if (!mpi_active && !has_refinement)
                return;

            ctx.use_mpi = mpi_active;
            if (!mpi_active)
            {
                bspec.blocks = {1, 1, 1};
                bspec.halo_radius = 1;
            }
            else if (bspec.blocks[0] <= 0 || bspec.blocks[1] <= 0 || bspec.blocks[2] <= 0)
            {
                bspec.blocks = {mpi_size, 1, 1};
            }

            domain::BlockForest forest =
                has_refinement
                    ? domain::DomainDecomposer::generate_hierarchical(
                          ctx.global_domain.Nx, ctx.global_domain.Ny, ctx.global_domain.Nz, bspec,
                          refinement)
                    : domain::DomainDecomposer::generate_uniform(
                          ctx.global_domain.Nx, ctx.global_domain.Ny, ctx.global_domain.Nz, bspec);
            forest.set_global_grid(ctx.global_domain);

            decomposition::ensure_builtin_balancers_linked();
            using BalancerRegistry =
                core::Registry<std::string, std::unique_ptr<decomposition::ILoadBalancer>>;
            auto balancer = BalancerRegistry::instance().try_create(assign_mode_str);
            if (!balancer)
            {
                OPENCAL_WARN("Unsupported AssignMode '", assign_mode_str,
                             "'.  Falling back to GreedyBalancer.");
                balancer = std::make_unique<decomposition::GreedyBalancer>();
            }

            LatticeTag lattice_tag = ctx.model.primary_lattice();
            std::vector<std::vector<core::Index>> rank_to_blocks;
            if (has_refinement)
            {
                ASSERT_ENSURE(forest.blocks().size() >= static_cast<std::size_t>(mpi_size) * 2u,
                              ConfigValidationFailed, "Domain.Decomposition.Blocks",
                              "a two-level refinement needs at least one coarse and one fine "
                              "block per rank");
                const GridSpec fine_grid = [&]()
                {
                    GridSpec fine = ctx.global_domain;
                    fine.Nx = fine.Nx > 1 ? fine.Nx * 2 : 1;
                    fine.Ny = fine.Ny > 1 ? fine.Ny * 2 : 1;
                    fine.Nz = fine.Nz > 1 ? fine.Nz * 2 : 1;
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        const core::Index extent = axis == 0   ? ctx.global_domain.Nx
                                                   : axis == 1 ? ctx.global_domain.Ny
                                                               : ctx.global_domain.Nz;
                        if (extent > 1)
                            fine.dx[axis] = ctx.global_domain.dx[axis] / core::real_t(2);
                    }
                    return fine;
                }();
                ctx.fine_global_domain = fine_grid;
                // Coarse weights use the base grid, fine weights the refined one.
                domain::BlockForest coarse_forest;
                domain::BlockForest fine_forest;
                for (const auto &block : forest.blocks())
                {
                    if (block->level() == 0)
                        coarse_forest.add_block(block);
                    else
                        fine_forest.add_block(block);
                }
                const auto coarse_weights =
                    compute_block_weights(ctx, coarse_forest, ctx.global_domain);
                const auto fine_weights = compute_block_weights(ctx, fine_forest, fine_grid);
                // assign_level_blocks expects the forest order; build full
                // weights in forest.blocks() order.
                decomposition::BlockWeights full_weights(forest.blocks().size(), 1);
                std::size_t ci = 0, fi = 0;
                for (std::size_t i = 0; i < forest.blocks().size(); ++i)
                {
                    if (forest.blocks()[i]->level() == 0)
                        full_weights[i] = coarse_weights[ci++];
                    else
                        full_weights[i] = fine_weights[fi++];
                }
                if (mpi_active)
                {
                    auto coarse_assignment =
                        assign_level_blocks(forest, 0, mpi_size, *balancer, full_weights);
                    auto fine_assignment =
                        assign_level_blocks(forest, 1, mpi_size, *balancer, full_weights);
                    rank_to_blocks.assign(static_cast<std::size_t>(mpi_size), {});
                    for (int rank = 0; rank < mpi_size; ++rank)
                    {
                        auto &target = rank_to_blocks[static_cast<std::size_t>(rank)];
                        for (core::Index id : coarse_assignment[static_cast<std::size_t>(rank)])
                            target.push_back(id);
                        for (core::Index id : fine_assignment[static_cast<std::size_t>(rank)])
                            target.push_back(id);
                    }
                }
                else
                {
                    rank_to_blocks.assign(1, {});
                    for (const auto &block : forest.blocks())
                        rank_to_blocks[0].push_back(block->block_id());
                }
            }
            else
            {
                const auto weights = compute_block_weights(ctx, forest, ctx.global_domain);
                rank_to_blocks = balancer->assign(forest, mpi_size, weights);
            }

            const auto all_infos = communication::HaloTopologyBuilder::build(forest, rank_to_blocks,
                                                                             lattice_tag, mpi_rank);
            ctx.all_mpi_blocks.clear();
            ctx.fine_mpi_blocks.clear();
            ctx.local_domain.blocks.clear();
            ctx.fine_local_blocks.clear();
            for (const auto &info : all_infos)
            {
                if (info.block.level() == 0)
                {
                    if (mpi_active)
                        ctx.all_mpi_blocks.push_back(info);
                    if (info.owner_rank == mpi_rank)
                        ctx.local_domain.blocks.push_back(info);
                }
                else
                {
                    if (mpi_active)
                        ctx.fine_mpi_blocks.push_back(info);
                    if (info.owner_rank == mpi_rank)
                        ctx.fine_local_blocks.push_back(info);
                }
            }
            ctx.local_domain.owner_rank = mpi_rank;
            if (has_refinement)
            {
                ctx.hierarchy_forest = std::make_shared<domain::BlockForest>(std::move(forest));
            }

            if (mpi_active)
            {
                // 没有块的 rank 装不出观测器，采样时也不会进入集合通信：
                // 它会让其余 rank 在第一次观测归约处永久等待。用一次全局与
                // 归约在装配阶段统一拒绝这种分解。
                bool has_blocks = !ctx.local_domain.blocks.empty();
                if (has_refinement)
                    has_blocks = has_blocks && !ctx.fine_local_blocks.empty();
                const bool all_ranks_have_blocks = communication::global_land(has_blocks);
                ASSERT_ENSURE(all_ranks_have_blocks, ConfigValidationFailed,
                              "Domain.Decomposition.Blocks",
                              "the decomposition assigned no block to at least one rank; "
                              "every rank must own at least one block of each level");
                if (has_blocks)
                {
                    OPENCAL_INFO_ALL("MPI: rank ", mpi_rank, "/", mpi_size, " owns ",
                                     ctx.local_domain.blocks.size(), " block(s) (global: ",
                                     static_cast<long long>(ctx.global_domain.Nx), "×",
                                     static_cast<long long>(ctx.global_domain.Ny), "×",
                                     static_cast<long long>(ctx.global_domain.Nz), ")");
                    if (has_refinement)
                        OPENCAL_INFO_ALL("MPI: rank ", mpi_rank,
                                         " refinement fine blocks: ", ctx.fine_local_blocks.size());
                }
            }
            else if (has_refinement)
            {
                OPENCAL_INFO("Refinement: coarse blocks=", ctx.local_domain.blocks.size(),
                             ", fine blocks=", ctx.fine_local_blocks.size(), " (level 1, ratio 2)");
            }
        }

        // ═══ 4. 逐块的物理标志场与材质编号 ═══

        static void compile_mpi_local_data(CompileContext &ctx)
        {
            auto &sim = ctx.sim;
            const auto &s = ctx.spec;

            sim.blocks.clear();
            const bool use_block_infos = ctx.use_mpi || ctx.use_explicit_blocks;
            sim.blocks.reserve(use_block_infos ? ctx.local_domain.blocks.size() : 1u);
            const domain::GridGeometry global_geometry(ctx.global_domain);

            auto add_block =
                [&](const communication::MpiBlockInfo *info) -> SimulationAssembly::BlockState &
            {
                auto &blk = sim.blocks.emplace_back();
                if (info)
                {
                    ASSERT_ENSURE(info->block.per_x() == global_geometry.periodic(0) &&
                                      info->block.per_y() == global_geometry.periodic(1) &&
                                      info->block.per_z() == global_geometry.periodic(2),
                                  ConfigValidationFailed, "Domain.Decomposition",
                                  "decomposed block periodicity disagrees with the global domain");
                    blk.info = *info;
                    blk.has_block_info = true;
                    blk.distributed = ctx.use_mpi;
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

            if (use_block_infos)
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
            sim.mpi_blocks =
                ctx.use_mpi ? ctx.all_mpi_blocks : std::vector<communication::MpiBlockInfo>{};
        }

        // ═══ 5. Assembly base ═══

        static void compile_assembly_base(CompileContext &ctx)
        {
            ctx.sim.material_table = ctx.material_table;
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

    void compile_case(const Config &config, IPhysicsModel &model, SimulationAssembly &sim,
                      const std::string &output_dir)
    {
        CompileContext ctx{.spec = config,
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
        sim.hierarchy_forest = ctx.hierarchy_forest;

        // A static two-level refinement compiles the level-1 blocks into a
        // second assembly with the fine global grid and a viscosity-matched
        // relaxation rate; the scheme builder wires both levels on the driver.
        if (ctx.refinement_enabled)
        {
            auto fine_assembly = std::make_shared<SimulationAssembly>();
            fine_assembly->refinement_level = 1;
            fine_assembly->auxiliary = true;
            fine_assembly->omega_override = ctx.fine_omega;
            fine_assembly->refinement_ratio = ctx.refinement_ratio;
            fine_assembly->hierarchy_forest = ctx.hierarchy_forest;
            sim.refinement_ratio = ctx.refinement_ratio;
            fine_assembly->driver = std::make_unique<pipeline::Driver>();
            sim.fine_level = fine_assembly;

            CompileContext fine_ctx{.spec = config,
                                    .model = model,
                                    .root = config.root,
                                    .output_dir = output_dir,
                                    .sim = *fine_assembly};
            fine_ctx.prep = ctx.prep;
            fine_ctx.zone_material_ids = ctx.zone_material_ids;
            fine_ctx.material_table = ctx.material_table;
            fine_ctx.global_domain = ctx.fine_global_domain;
            fine_ctx.global_Nx = fine_ctx.global_domain.Nx;
            fine_ctx.global_Ny = fine_ctx.global_domain.Ny;
            fine_ctx.global_Nz = fine_ctx.global_domain.Nz;
            fine_ctx.use_mpi = ctx.use_mpi;
            fine_ctx.use_explicit_blocks = true;
            fine_ctx.local_domain.blocks = ctx.fine_local_blocks;
            fine_ctx.local_domain.owner_rank = ctx.local_domain.owner_rank;
            fine_ctx.all_mpi_blocks = ctx.fine_mpi_blocks;
            compile_common_storage(fine_ctx);
        }

        // The driver is representation-agnostic: it advances whatever scheme
        // the registry returns.
        sim.driver = std::make_unique<pipeline::Driver>();

        // Every observer — user, representation, infrastructure — lands in one
        // collection; install() is the only place that touches the driver's
        // observer list.  Termination inputs are registered by their builders
        // directly on the driver.
        pipeline::Observation observations;

        pipeline::SchemeBuildContext build_ctx{.spec = config,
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
