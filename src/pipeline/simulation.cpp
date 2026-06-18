#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/observers/observer_output.hpp>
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
#include <OpenCAL/domain/block_domain_extras.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/decomposition/load_balancer.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/local_domain.hpp>
#include <OpenCAL/pipeline/convergence_monitor.hpp>
#include <OpenCAL/pipeline/statistics_convergence_monitor.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/observer_factory_registry.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>

#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/backend/gpu_sweep.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/backend/gpu_sweep_boundary.hpp>
#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/backend/gpu_compiler.hpp>
#include <OpenCAL/backend/cuda_device_buffer.hpp>
#include <OpenCAL/communication/distributed_topology.hpp>
#include <OpenCAL/communication/halo_exchange.hpp>
#endif

namespace opencal
{

// ============================================================================
//  CompileContext — holds intermediate state during Simulation::compile()
// ============================================================================

#ifdef OPENCAL_ENABLE_CUDA
namespace {
struct GpuBoundaryDispatch {
    LatticeTag  lattice_tag = LatticeTag::D2Q9;
    core::real_t* d_pdf  = nullptr;
    core::real_t* d_macro = nullptr;
    const uint8_t* d_flags_ptr = nullptr;
    core::Index N_total = 0;
};
}
#endif

namespace {

// Helper for std::visit pattern matching
template<class... Ts> struct overloaded : Ts... { using Ts::operator()...; };
template<class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

struct CompileContext {
    // Core references (from Simulation members)
    SimulationSpec& spec;
    IPhysicsModel& model;
    std::optional<cfg::View>& root_view;

    // Preprocessing result (optional — FlagField has no default ctor)
    std::optional<preprocessing::PreprocessingResult> prep;

    // Grid (may be modified by MPI decomposition)
    core::Index Nx = 0, Ny = 0, Nz = 0, num_nodes = 0;

    // MPI state
    bool use_mpi = false;
    core::Index global_Nx = 0, global_Ny = 0, global_Nz = 0;
    bool global_per_x = false, global_per_y = false, global_per_z = false;
    communication::MpiBlockInfo my_block_info;
    pipeline::LocalDomain local_domain;
    std::vector<communication::MpiBlockInfo> all_mpi_blocks;

    // Physical FlagField (built from global FlagField + MPI decomposition).
    // Consumed by compile_classify_and_build().
    domain::FlagField physical_flag_field{0};

    // GridClassifier outputs (consumed by later compilation phases)
    std::vector<core::Index> ghost_sync_map;
    std::vector<domain::PointClass> point_classes;

    // Material data (consumed from Simulation members)
    std::vector<int16_t>& material_ids;
    MaterialTable& material_table;

    // The assembly being built (reference to compile() local — avoids
    // dangling pointer when MpiHaloExchange stores &sim)
    SimulationAssembly& sim;

#ifdef OPENCAL_ENABLE_CUDA
    // GPU state shared between compile_gpu_setup() and compile_boundaries()
    std::vector<std::shared_ptr<backend::GpuBoundarySweep>> gpu_boundary_sweeps;
    std::vector<GpuBoundaryDispatch> gpu_boundary_dispatches;
    std::vector<std::shared_ptr<backend::GpuCollisionSweep>> gpu_collision_sweeps;
#endif
};

// Forward declarations
static void compile_preprocessing(CompileContext& ctx);
static void compile_materials(CompileContext& ctx);
static void compile_mpi_decomposition(CompileContext& ctx);
static void compile_mpi_local_data(CompileContext& ctx);
static void compile_classify_and_build(CompileContext& ctx);
static void compile_assembly_base(CompileContext& ctx);
static void compile_storage_and_init(CompileContext& ctx);
static void compile_gpu_setup(CompileContext& ctx);
static void compile_collision_sweeps(CompileContext& ctx);
static void compile_boundaries(CompileContext& ctx);
static void compile_observers(CompileContext& ctx);
static void compile_convergence(CompileContext& ctx);
static void compile_mpi_halo(CompileContext& ctx);
static void compile_diagnostics(const CompileContext& ctx);

} // anonymous namespace

// ============================================================================
//  add_zones_to_pipeline (unchanged)
// ============================================================================

    void add_zones_to_pipeline(preprocessing::PreprocessingPipeline &pp,
                               cfg::View zones_view)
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
            core::NodeFlag flag = preprocessing::map_boundary_kind_to_flag(bk);
            if (flag == core::NodeFlag::FLUID && !bk.empty())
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
                int ax = 2;
                std::string s_ax = core::get_val_or<std::string>(geom.value(), "axis", "z");
                if (s_ax == "x")
                    ax = 0;
                else if (s_ax == "y")
                    ax = 1;
                core::real_t h = core::get_val_or<core::real_t>(geom.value(), "height", 0.0f);
                ind = std::make_shared<preprocessing::CylinderIndicator>(c, r, ax, h);
            }
            else if (*gt == "Sphere")
            {
                auto c = core::get_vec_or<core::real_t, 3>(geom.value(), "center");
                core::real_t r = core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
                ind = std::make_shared<preprocessing::SphereIndicator>(c, r);
            }
            if (ind)
                pp.add_zone(name, std::move(ind), flag, bk, vel, density, wall_dir, wall_axis, temperature, material_name);
        }
    }

    Simulation Simulation::from_yaml(cfg::View root_view,
                                     const std::string &name,
                                     const std::string &output_dir)
    {
        // 1. Determine model name
        std::string model_name = core::get_val_or<std::string>(root_view, "Physics.Model", "IsothermalFlow");

        // 2. Create model via ModelRegistry
        auto model = ModelRegistry::instance().create(model_name, root_view);
        if (!model)
        {
            OPENCAL_ERROR("Unknown physics model '", model_name, "'");
        }
        ASSERT_ENSURE(model != nullptr, ConfigValidationFailed, "Physics.Model",
                      "Unknown model: " + model_name);

        OPENCAL_INFO("Physics model: ", model->name());

        // 3. Grid computation
        Simulation sim;
        sim.spec_.name = name;
        sim.output_dir_ = output_dir;
        sim.root_view_ = root_view;

        int64_t resolution = core::get_val_or<int64_t>(root_view, "Domain.Resolution", 0);
        ASSERT_ENSURE(resolution >= 2, ConfigValidationFailed, "Domain.Resolution",
                      "Domain.Resolution must be >= 2");

        double L0_phys = 0.0;
        bool has_L0 = false;

        // Priority 1: user-specified L0
        auto phys_view = root_view.subobj("Physics");
        if (phys_view)
        {
            auto L0_opt = core::get_opt<double>(phys_view.value(), "L0");
            if (L0_opt && *L0_opt > 0)
            {
                L0_phys = *L0_opt;
                has_L0 = true;
                OPENCAL_INFO("L0 from user config: ", L0_phys, " m");
            }
        }

        // Priority 2: auto-detect from zone geometry
        auto zones_obj = root_view.subobj("Zones");
        if (!has_L0 && zones_obj)
        {
            auto detected = preprocessing::detect_L0_from_zones(*zones_obj);
            if (detected)
            {
                L0_phys = *detected;
                has_L0 = true;
            }
        }

        // Compute grid from zones
        if (zones_obj)
        {
            auto zones_arr = zones_obj->array_view();
            if (zones_arr && zones_arr->size() > 0)
            {
                if (!has_L0)
                {
                    core::Vector<core::real_t, 3> vmin{1e30f, 1e30f, 1e30f};
                    core::Vector<core::real_t, 3> vmax{-1e30f, -1e30f, -1e30f};
                    for (size_t i = 0; i < zones_arr->size(); ++i)
                    {
                        auto zv = zones_obj->at(i);
                        if (!zv)
                            continue;
                        auto geom = zv->subobj("geometry");
                        if (!geom)
                            continue;
                        auto gt = core::get_opt<std::string>(geom.value(), "type");
                        if (!gt || *gt == "Plane")
                            continue;
                        if (*gt == "Box")
                        {
                            if (!geom->lookup("min") || !geom->lookup("max"))
                                continue;
                            auto lo = core::get_vec_or<core::real_t, 3>(geom.value(), "min");
                            auto hi = core::get_vec_or<core::real_t, 3>(geom.value(), "max");
                            for (int j = 0; j < 3; ++j)
                            {
                                vmin[j] = std::min(vmin[j], lo[j]);
                                vmax[j] = std::max(vmax[j], hi[j]);
                            }
                        }
                        else if (*gt == "Cylinder")
                        {
                            auto c = core::get_vec_or<core::real_t, 3>(geom.value(), "center");
                            core::real_t r = core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
                            core::real_t h = core::get_val_or<core::real_t>(geom.value(), "height", 0.0f);
                            std::string s_ax = core::get_val_or<std::string>(geom.value(), "axis", "z");
                            core::real_t hh = h * 0.5f;
                            core::Vector<core::real_t, 3> ext{r, r, r};
                            if (s_ax == "x")
                                ext[0] = hh;
                            else if (s_ax == "y")
                                ext[1] = hh;
                            else
                                ext[2] = hh;
                            for (int j = 0; j < 3; ++j)
                            {
                                vmin[j] = std::min(vmin[j], c[j] - ext[j]);
                                vmax[j] = std::max(vmax[j], c[j] + ext[j]);
                            }
                        }
                        else if (*gt == "Sphere")
                        {
                            auto c = core::get_vec_or<core::real_t, 3>(geom.value(), "center");
                            core::real_t r = core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
                            for (int j = 0; j < 3; ++j)
                            {
                                vmin[j] = std::min(vmin[j], c[j] - r);
                                vmax[j] = std::max(vmax[j], c[j] + r);
                            }
                        }
                    }
                    if (vmin[0] < 1e29f)
                    {
                        double ex = static_cast<double>(vmax[0] - vmin[0]);
                        double ey = static_cast<double>(vmax[1] - vmin[1]);
                        double ez = static_cast<double>(vmax[2] - vmin[2]);
                        L0_phys = ex;
                        if (ey > L0_phys)
                            L0_phys = ey;
                        if (ez > L0_phys)
                            L0_phys = ez;
                        has_L0 = true;
                        OPENCAL_INFO("L0 from domain extent: ", L0_phys, " m");
                    }
                }
                ASSERT_ENSURE(has_L0, ConfigValidationFailed, "Physics.L0",
                              "All dimensions are periodic or no zones found — specify Physics.L0");

                sim.spec_.grid = preprocessing::compute_grid(*zones_obj, resolution, L0_phys);
            }
        }

        // Periodicity
        if (auto periodic = root_view.lookup("Domain.Periodic"))
        {
            if (auto per_arr = periodic->array_view())
            {
                for (size_t i = 0; i < per_arr->size(); ++i)
                {
                    if (auto n = periodic->at(i))
                    {
                        auto ax = core::get_val_or<std::string>(n.value(), "");
                        if (ax == "x" || ax == "X")
                            sim.spec_.grid.per_x = true;
                        if (ax == "y" || ax == "Y")
                            sim.spec_.grid.per_y = true;
                        if (ax == "z" || ax == "Z")
                            sim.spec_.grid.per_z = true;
                    }
                }
            }
        }

        // 4. Derive physics
        if (L0_phys > 0)
            model->set_L0(L0_phys);
        sim.spec_.physics = model->derive_physics(sim.spec_.grid);
        sim.spec_.physics.validate();

        // 5. Execution spec (includes Backend, Convergence, Observers)
        sim.spec_.execution = ExecutionSpec::from_view(root_view);

        // 6. InitialCondition
        if (auto init_view = root_view.lookup("InitialCondition"))
        {
            sim.spec_.init.type = core::get_val_or<std::string>(init_view.value(), "type", "Equilibrium");
            auto obj_res = init_view.value().object_view();
            if (obj_res && *obj_res)
            {
                for (const auto &[k, v] : (*obj_res)->props)
                {
                    if (k == "type")
                        continue;
                    if (std::holds_alternative<int64_t>(v))
                    {
                        sim.spec_.init.params[k] = std::get<int64_t>(v);
                    }
                    else if (std::holds_alternative<double>(v))
                    {
                        sim.spec_.init.params[k] = std::get<double>(v);
                    }
                    else if (std::holds_alternative<std::string>(v))
                    {
                        sim.spec_.init.params[k] = std::get<std::string>(v);
                    }
                    else if (std::holds_alternative<bool>(v))
                    {
                        sim.spec_.init.params[k] = std::get<bool>(v);
                    }
                    else
                    {
                        OPENCAL_ERROR("InitialCondition: unknown type for parameter '", k, "'");
                        ASSERT_ENSURE(false, ConfigValidationFailed, "InitialCondition", "Unknown type for parameter: " + k);
                    }
                }
            }
        }

        // 7. Keep model alive
        sim.model_ = std::move(model);
        return sim;
    }

// ============================================================================
//  Simulation::compile() — orchestrates the compilation pipeline
// ============================================================================

    SimulationAssembly Simulation::compile()
    {
        // sim is a local variable — eligible for NRVO.  MpiHaloExchange
        // stores &sim, and with NRVO the returned object resides at the
        // same address, so the pointer remains valid across the return.
        SimulationAssembly sim;
        CompileContext ctx{
            .spec = spec_,
            .model = *model_,
            .root_view = root_view_,
            .material_ids = _material_ids_,
            .material_table = _material_table_,
            .sim = sim
        };

        compile_preprocessing(ctx);
        compile_materials(ctx);
        compile_mpi_decomposition(ctx);
        compile_mpi_local_data(ctx);
        compile_classify_and_build(ctx);
        compile_assembly_base(ctx);
        compile_storage_and_init(ctx);
        compile_collision_sweeps(ctx);   // Must run before compile_gpu_setup:
                                         // GPU sweeps need d.dynamics != nullptr
        compile_gpu_setup(ctx);

        // Body force injection
        if (ctx.spec.physics.body_force && !ctx.sim.distributions.empty()
            && ctx.sim.distributions[0].dynamics)
        {
            ctx.sim.distributions[0].dynamics->set_body_force(
                *ctx.spec.physics.body_force);
        }

        // Interactions
        InteractionRegistry ir;
        ir.apply(ctx.sim, ctx.model.coupling_specs());

        // Mixture velocity (lazy — only when >= 2 fluid distributions)
        if (ctx.sim.fluid_count() >= 2)
        {
            ctx.sim.mixture_velocity_storage =
                std::make_shared<domain::FieldStorage>(ctx.num_nodes, 4);
            ctx.sim.mixture_velocity.emplace(
                *ctx.sim.mixture_velocity_storage,
                ctx.spec.grid.Nx, ctx.spec.grid.Ny, ctx.spec.grid.Nz,
                ctx.spec.grid.per_x, ctx.spec.grid.per_y, ctx.spec.grid.per_z);
        }

        compile_boundaries(ctx);
        compile_observers(ctx);
        compile_convergence(ctx);
        compile_mpi_halo(ctx);
        compile_diagnostics(ctx);

        // Escape hatch: model-specific assembly
        ctx.model.assemble(ctx.sim, ctx.spec);

        OPENCAL_INFO("Compilation complete: '", ctx.spec.name, "'");
        return sim;
    }

// ============================================================================
//  Extracted compilation phases
// ============================================================================

namespace {

// ═══ 1. Preprocessing ═══

static void compile_preprocessing(CompileContext& ctx)
{
    auto& s = ctx.spec;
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
    if (auto zv = ctx.root_view->subobj("Zones"))
        add_zones_to_pipeline(pp, *zv);
    ctx.prep = pp.execute();

    OPENCAL_INFO("Preprocessing: fluid=",
                 static_cast<long long>(ctx.prep->index_lists.fluid().size()),
                 " solid=",
                 static_cast<long long>(ctx.prep->index_lists.solid_bounce_back().size()));
}

// ═══ 2. Material system ═══

static void compile_materials(CompileContext& ctx)
{
    MaterialTable mat_table;
    std::unordered_map<std::string, int> name_to_id;
    mat_table.push_back(Material{"default"});
    name_to_id[""] = 0;

    if (auto mat_section = ctx.root_view->subobj("Materials"))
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

static void compile_mpi_decomposition(CompileContext& ctx)
{
    auto& s = ctx.spec;
    ctx.global_Nx = ctx.Nx;
    ctx.global_Ny = ctx.Ny;
    ctx.global_Nz = ctx.Nz;
    ctx.global_per_x = s.grid.per_x;
    ctx.global_per_y = s.grid.per_y;
    ctx.global_per_z = s.grid.per_z;
    ctx.use_mpi = false;

#ifdef OPENCAL_ENABLE_MPI
    {
        auto& mpi = communication::MpiGuard::instance();
        if (mpi.enabled()) {
            ctx.use_mpi = true;

            // ── Read decomposition spec from YAML ────────────────────
            domain::BlockDecompositionSpec bspec;
            bspec.blocks = {mpi.size(), 1, 1};  // default: 1D along X
            bspec.halo_radius = 1;
            bspec.per_x = s.grid.per_x;
            bspec.per_y = s.grid.per_y;
            bspec.per_z = s.grid.per_z;
            std::string assign_mode_str = "Greedy";
            std::string pack_mode_str  = "FullPdf";

            if (ctx.root_view) {
                // Read Blocks array
                if (auto dv = ctx.root_view->lookup("Domain.Decomposition.Blocks")) {
                    if (auto arr = dv->array_view()) {
                        for (std::size_t i = 0; i < arr->size() && i < 3; ++i) {
                            auto child = dv->at(i);
                            if (child)
                                bspec.blocks[i] = static_cast<int>(
                                    core::get_val_or<int64_t>(child.value(),
                                        static_cast<int64_t>(bspec.blocks[i])));
                        }
                    }
                }
                if (auto dv = ctx.root_view->lookup("Domain.Decomposition.HaloRadius"))
                    bspec.halo_radius = core::get_val_or<int64_t>(dv.value(), int64_t(1));
                assign_mode_str = core::get_val_or<std::string>(*ctx.root_view,
                    "Domain.Decomposition.AssignMode", std::string("Greedy"));
                pack_mode_str = core::get_val_or<std::string>(*ctx.root_view,
                    "Execution.Communication.PdfMode", std::string("FullPdf"));
            }

            // Pass periodic flags so that block-level adjacency wraps
            // for decomposed periodic axes (e.g., Poiseuille flow).
            bspec.per_x = s.grid.per_x;
            bspec.per_y = s.grid.per_y;
            bspec.per_z = s.grid.per_z;

            // 1. Generate blocks
            auto forest = domain::DomainDecomposer::generate_uniform(
                ctx.global_Nx, ctx.global_Ny, ctx.global_Nz, bspec);

            // 2. Create load balancer
            auto balancer = core::ComponentFactory<decomposition::ILoadBalancer>::instance().create(assign_mode_str);
            if (!balancer) {
                OPENCAL_WARN("Unsupported AssignMode '", assign_mode_str,
                             "'.  Falling back to GreedyBalancer.");
                balancer = std::make_unique<decomposition::GreedyBalancer>();
            }

            auto rank_to_blocks = balancer->assign(forest, mpi.size(),
                ctx.use_mpi ? &ctx.prep->flag_field : nullptr);

            // 3. Build communication metadata
            int lattice_q = 27;
            {
                auto dist_specs = ctx.model.distribution_specs();
                if (!dist_specs.empty()) {
                    lattice_q = ::opencal::lattice_q(dist_specs[0].lattice);
                }
            }
            ctx.all_mpi_blocks = communication::HaloTopologyBuilder::build(
                forest, rank_to_blocks, lattice_q);

            // 4. Collect my blocks + build LocalDomain
            for (auto& info : ctx.all_mpi_blocks) {
                if (info.owner_rank == mpi.rank())
                    ctx.local_domain.blocks.push_back(info);
            }
            ctx.local_domain.owner_rank = mpi.rank();

            if (ctx.local_domain.blocks.empty()) {
                OPENCAL_ERROR("MPI: rank ", mpi.rank(),
                              " has no blocks assigned");
            } else {
                ctx.my_block_info = ctx.local_domain.blocks[0];

                core::Index local_Nx = ctx.my_block_info.local_Nx;
                core::Index local_Ny = ctx.my_block_info.local_Ny;
                core::Index local_Nz = ctx.my_block_info.local_Nz;
                ctx.Nx = local_Nx;
                ctx.Ny = local_Ny;
                ctx.Nz = local_Nz;
                ctx.num_nodes = local_Nx * local_Ny * local_Nz;
                s.grid.Nx = local_Nx;
                s.grid.Ny = local_Ny;
                s.grid.Nz = local_Nz;

                // For decomposed axes, MPI halo exchange handles cross-rank
                // communication (including periodic wrapping).  Disable
                // cell-level periodic wrapping in PdfView/MacroView so that
                // neighbor_index() doesn't incorrectly wrap within the local
                // block — inner nodes at MPI boundaries will read the
                // correctly-filled halo layer instead.
                if (bspec.blocks[0] > 1) s.grid.per_x = false;
                if (bspec.blocks[1] > 1) s.grid.per_y = false;
                if (bspec.blocks[2] > 1) s.grid.per_z = false;

                OPENCAL_INFO_ALL("MPI: rank ", mpi.rank(), "/", mpi.size(),
                                 " — block ", static_cast<long long>(ctx.my_block_info.block_id),
                                 " local grid ", static_cast<long long>(local_Nx),
                                 "×", static_cast<long long>(local_Ny),
                                 "×", static_cast<long long>(local_Nz),
                                 " (global: ",
                                 static_cast<long long>(ctx.global_Nx),
                                 "×", static_cast<long long>(ctx.global_Ny),
                                 "×", static_cast<long long>(ctx.global_Nz), ")");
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

static void compile_mpi_local_data(CompileContext& ctx)
{
    domain::FlagField local_flag_field(ctx.num_nodes);
    if (ctx.use_mpi) {
        const int hx = ctx.my_block_info.halo_x;
        const int hy = ctx.my_block_info.halo_y;
        const int hz = ctx.my_block_info.halo_z;
        const core::Index inner_Nx = ctx.Nx - 2 * hx;
        const core::Index inner_Ny = ctx.Ny - 2 * hy;
        const core::Index inner_Nz = ctx.Nz - 2 * hz;

        for (core::Index iz = 0; iz < ctx.Nz; ++iz) {
            int iz_rel = static_cast<int>(iz) - hz;
            bool z_ghost = (iz_rel < 0) || (iz_rel >= static_cast<int>(inner_Nz));

            for (core::Index iy = 0; iy < ctx.Ny; ++iy) {
                int iy_rel = static_cast<int>(iy) - hy;
                bool y_ghost = (iy_rel < 0) || (iy_rel >= static_cast<int>(inner_Ny));

                for (core::Index ix = 0; ix < ctx.Nx; ++ix) {
                    core::Index local_idx = iz * ctx.Ny * ctx.Nx + iy * ctx.Nx + ix;
                    int ix_rel = static_cast<int>(ix) - hx;
                    bool x_ghost = (ix_rel < 0) || (ix_rel >= static_cast<int>(inner_Nx));

                    if (x_ghost || y_ghost || z_ghost) {
                        int gx = static_cast<int>(ctx.my_block_info.global_offset_x) + ix_rel;
                        int gy = static_cast<int>(ctx.my_block_info.global_offset_y) + iy_rel;
                        int gz = static_cast<int>(ctx.my_block_info.global_offset_z) + iz_rel;

                        if (ctx.global_per_x && ctx.global_Nx > 0) gx = (gx % static_cast<int>(ctx.global_Nx) + static_cast<int>(ctx.global_Nx)) % static_cast<int>(ctx.global_Nx);
                        if (ctx.global_per_y && ctx.global_Ny > 0) gy = (gy % static_cast<int>(ctx.global_Ny) + static_cast<int>(ctx.global_Ny)) % static_cast<int>(ctx.global_Ny);
                        if (ctx.global_per_z && ctx.global_Nz > 0) gz = (gz % static_cast<int>(ctx.global_Nz) + static_cast<int>(ctx.global_Nz)) % static_cast<int>(ctx.global_Nz);

                        bool in_global = (gx >= 0 && gx < static_cast<int>(ctx.global_Nx))
                                      && (gy >= 0 && gy < static_cast<int>(ctx.global_Ny))
                                      && (gz >= 0 && gz < static_cast<int>(ctx.global_Nz));
                        if (in_global) {
                            core::Index global_idx = static_cast<core::Index>(gz) * ctx.global_Ny * ctx.global_Nx
                                                   + static_cast<core::Index>(gy) * ctx.global_Nx
                                                   + static_cast<core::Index>(gx);
                            local_flag_field.set_flag(local_idx,
                                ctx.prep->flag_field.get_flag(global_idx));
                        } else {
                            local_flag_field.set_flag(local_idx,
                                core::NodeFlag::SOLID_BOUNCE_BACK);
                        }
                    } else {
                        core::Index global_idx =
                            static_cast<core::Index>(ix_rel + static_cast<int>(ctx.my_block_info.global_offset_x))
                          + static_cast<core::Index>(iy_rel + static_cast<int>(ctx.my_block_info.global_offset_y)) * ctx.global_Nx
                          + static_cast<core::Index>(iz_rel + static_cast<int>(ctx.my_block_info.global_offset_z)) * ctx.global_Ny * ctx.global_Nx;
                        local_flag_field.set_flag(local_idx,
                            ctx.prep->flag_field.get_flag(global_idx));
                    }
                }
            }
        }
    } else {
        local_flag_field = ctx.prep->flag_field;
    }

    // ── Store physical FlagField for GridClassifier ──
    ctx.physical_flag_field = std::move(local_flag_field);

    if (ctx.use_mpi) {
        const int hx = ctx.my_block_info.halo_x;
        const int hy = ctx.my_block_info.halo_y;
        const int hz = ctx.my_block_info.halo_z;
        const core::Index inner_Nx = ctx.Nx - 2 * hx;
        const core::Index inner_Ny = ctx.Ny - 2 * hy;
        const core::Index inner_Nz = ctx.Nz - 2 * hz;

        auto is_mpi_ghost = [&](core::Index ix, core::Index iy, core::Index iz) -> bool {
            int ix_rel = static_cast<int>(ix) - hx;
            int iy_rel = static_cast<int>(iy) - hy;
            int iz_rel = static_cast<int>(iz) - hz;
            if ((ix_rel >= 0 && ix_rel < static_cast<int>(inner_Nx)) &&
                (iy_rel >= 0 && iy_rel < static_cast<int>(inner_Ny)) &&
                (iz_rel >= 0 && iz_rel < static_cast<int>(inner_Nz)))
                return false;
            int gx = static_cast<int>(ctx.my_block_info.global_offset_x) + ix_rel;
            int gy = static_cast<int>(ctx.my_block_info.global_offset_y) + iy_rel;
            int gz = static_cast<int>(ctx.my_block_info.global_offset_z) + iz_rel;

            if (ctx.global_per_x && ctx.global_Nx > 0) gx = (gx % static_cast<int>(ctx.global_Nx) + static_cast<int>(ctx.global_Nx)) % static_cast<int>(ctx.global_Nx);
            if (ctx.global_per_y && ctx.global_Ny > 0) gy = (gy % static_cast<int>(ctx.global_Ny) + static_cast<int>(ctx.global_Ny)) % static_cast<int>(ctx.global_Ny);
            if (ctx.global_per_z && ctx.global_Nz > 0) gz = (gz % static_cast<int>(ctx.global_Nz) + static_cast<int>(ctx.global_Nz)) % static_cast<int>(ctx.global_Nz);

            return (gx >= 0 && gx < static_cast<int>(ctx.global_Nx) &&
                    gy >= 0 && gy < static_cast<int>(ctx.global_Ny) &&
                    gz >= 0 && gz < static_cast<int>(ctx.global_Nz));
        };

        for (core::Index idx = 0; idx < ctx.num_nodes; ++idx) {
            core::Index iz = idx / (ctx.Ny * ctx.Nx);
            core::Index iy = (idx / ctx.Nx) % ctx.Ny;
            core::Index ix = idx % ctx.Nx;

            if (is_mpi_ghost(ix, iy, iz)) {
                ctx.mpi_ghost_cells.push_back(idx);
            } else {
                core::NodeFlag flag = local_flag_field.get_flag(idx);
                local_idx_lists.add_node(idx, flag);
            }
        }
    } else {
        local_idx_lists = ctx.prep->index_lists;
    }

    // ── Build assembly base ──
    ctx.sim.use_mpi = ctx.use_mpi;
    ctx.sim.global_Nx = ctx.global_Nx;
    ctx.sim.global_Ny = ctx.global_Ny;
    ctx.sim.global_Nz = ctx.global_Nz;
    ctx.sim.mpi_blocks = std::move(ctx.all_mpi_blocks);
}

// ═══ 4b. GridClassifier — unified point classification + inner/outer ═══

static void compile_classify_and_build(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;

    OPENCAL_INFO("GridClassifier: classifying ", s.grid.alloc_num_nodes(), " nodes...");

    // ── Stage 1: classify every allocated node ──
    auto classify_result = domain::GridClassifier::classify_points(
        s.grid,
        ctx.physical_flag_field,
        ctx.use_mpi ? &ctx.my_block_info : nullptr,
        ctx.global_Nx, ctx.global_Ny, ctx.global_Nz);

    // ── Stage 2: split FLUID nodes into inner / outer ──
    if (!sim.distributions.empty()) {
        dispatch_by_lattice(sim.distributions[0].lattice_tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            domain::GridClassifier::build_inner_outer<L>(classify_result, s.grid);
        });
    }

    // ── Transfer results to sim ──
    sim.flag_field = std::make_shared<domain::FlagField>(
        std::move(classify_result.flag_field));
    sim.index_lists = std::make_shared<domain::IndexLists>(
        std::move(classify_result.index_lists));

    // ── Store ghost_sync_map and point_classes for later phases ──
    ctx.ghost_sync_map = std::move(classify_result.ghost_sync_map);
    ctx.point_classes  = std::move(classify_result.point_classes);
}

// ═══ 5. Assembly base ═══

static void compile_assembly_base(CompileContext& ctx)
{
    ctx.sim.scheduler = std::make_unique<pipeline::Scheduler>();
    ctx.sim.scheduler->set_stability_check_interval(
        static_cast<core::Index>(ctx.spec.execution.stability_check_interval));
    ctx.sim.scheduler->set_mpi_enabled(ctx.use_mpi);
    ctx.sim.material_ids = std::move(ctx.material_ids);
    ctx.sim.material_table = std::move(ctx.material_table);
    OPENCAL_INFO("Assembly base created.");
}

// ═══ 6. Storage allocation + PDF init + inner/outer + MPI inner/outer fix ═══

static void compile_storage_and_init(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;

    // ── Allocate storage from model declarations ──
    auto dist_specs = ctx.model.distribution_specs();
    for (auto &ds : dist_specs)
    {
        auto &d = sim.distributions.emplace_back();
        d.name = ds.name;
        d.lattice_tag = ds.lattice;
        d.has_macro_fields = ds.has_macro_fields;
        d.has_force_field = ds.has_force_field;
        d.tau = static_cast<core::real_t>(ds.tau);
        d.rho_init = static_cast<core::real_t>(ds.rho_init);

        d.pdf_storage = std::make_shared<domain::FieldStorage>(ctx.num_nodes, 2 * d.q());
        d.pdf_view_any = core::LatticeFactory::create_pdf_view(
            ds.lattice, *d.pdf_storage,
            s.grid.Nx, s.grid.Ny, s.grid.Nz,
            s.grid.per_x, s.grid.per_y, s.grid.per_z);

        if (ds.has_macro_fields)
        {
            d.macro_storage = std::make_shared<domain::FieldStorage>(ctx.num_nodes, 4);
            d.macro_view.emplace(*d.macro_storage,
                                 s.grid.Nx, s.grid.Ny, s.grid.Nz,
                                 s.grid.per_x, s.grid.per_y, s.grid.per_z);
        }
        if (ds.has_force_field)
        {
            d.force_storage = std::make_shared<domain::FieldStorage>(ctx.num_nodes, 3);
            d.force_view.emplace(*d.force_storage,
                                 s.grid.Nx, s.grid.Ny, s.grid.Nz,
                                 s.grid.per_x, s.grid.per_y, s.grid.per_z);
            sim.scheduler->add_force_field(*d.force_view);
        }
        for (auto &sf : ds.scalar_fields)
        {
            auto st = std::make_shared<domain::FieldStorage>(ctx.num_nodes, 1);
            d.scalar_views.emplace(sf, domain::ScalarView(
                                           *st, s.grid.Nx, s.grid.Ny, s.grid.Nz,
                                           s.grid.per_x, s.grid.per_y, s.grid.per_z));
            d.scalar_storages.push_back(std::move(st));
        }
    }

    OPENCAL_INFO("Storage allocated: ", sim.distributions.size(), " distribution(s).");

    // ── Model initialises PDF fields ──
    OPENCAL_INFO("Initializing PDF fields...");
    ctx.model.init_fields(sim, s, ctx.prep->zones, /*sdf*/ nullptr);
    OPENCAL_INFO("PDF fields initialized.");

    // ── Build inner/outer node lists ──
    OPENCAL_INFO("Building inner/outer node lists...");
    if (!sim.distributions.empty())
    {
        dispatch_by_lattice(sim.distributions[0].lattice_tag, [&](auto lat)
                            {
        using L = typename decltype(lat)::type;
        idx_lists.template build_inner_outer_lattice<L>(
            s.grid.Nx, s.grid.Ny, s.grid.Nz); });
    }

    // ── MPI: Fix inner/outer for MPI boundary ──
#ifdef OPENCAL_ENABLE_MPI
    if (ctx.use_mpi) {
        std::unordered_set<core::Index> ghost_set(
            ctx.mpi_ghost_cells.begin(), ctx.mpi_ghost_cells.end());
        ctx.mpi_ghost_cells.clear();

        std::vector<domain::CartOffset> mpi_offsets;
        for (auto& [dir, halo] : ctx.my_block_info.communication_halos)
            mpi_offsets.push_back(domain::lattice_dir_to_cartesian(dir));

        auto inner_span = idx_lists.inner_nodes();
        std::vector<core::Index> to_outer;

        for (core::Index idx : inner_span) {
            core::Index iz = idx / (ctx.Ny * ctx.Nx);
            core::Index iy = (idx / ctx.Nx) % ctx.Ny;
            core::Index ix = idx % ctx.Nx;
            bool is_mpi_adjacent = false;

            for (auto& off : mpi_offsets) {
                int nx = static_cast<int>(ix) + off.dx;
                int ny = static_cast<int>(iy) + off.dy;
                int nz = static_cast<int>(iz) + off.dz;
                if (nx < 0 || ny < 0 || nz < 0) continue;
                core::Index nidx = static_cast<core::Index>(nz) * ctx.Ny * ctx.Nx
                                 + static_cast<core::Index>(ny) * ctx.Nx
                                 + static_cast<core::Index>(nx);
                if (ghost_set.count(nidx)) {
                    is_mpi_adjacent = true;
                    break;
                }
            }
            if (is_mpi_adjacent)
                to_outer.push_back(idx);
        }

        idx_lists.reclassify_inner_to_outer(
            core::span<const core::Index>(to_outer.data(), to_outer.size()));

        OPENCAL_INFO_ALL("MPI: reclassified ", static_cast<long long>(to_outer.size()),
                         " inner → outer (MPI boundary adjacency)");
    }
#endif
}

// ═══ 7. GPU setup (gather offsets + collision sweeps) ═══

#ifdef OPENCAL_ENABLE_CUDA

/// Build collision parameter POD and upload to device (initial allocation).
/// Returns shared_ptr with cudaFree deleter.
static std::shared_ptr<void> make_collision_params_device(
    const std::string& coll_type,
    SimulationAssembly::Distribution& d,
    const SimulationSpec& s)
{
    // ── BGK / Regularized / Smagorinsky / Wale / CentralMoment ──────
    if (coll_type == "BGK" || coll_type == "Regularized"
        || coll_type == "Smagorinsky" || coll_type == "Wale"
        || coll_type == "CentralMoment") {
        backend::DeviceBgkParams hp;
        hp.omega = d.omega();
        hp.tau   = d.tau;
        hp.body_force = s.physics.body_force
            ? *s.physics.body_force
            : core::Vector<core::real_t, 3>{};
        auto* raw = backend::upload_device_params(hp);
        return std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
    }
    if (coll_type == "TRT") {
        backend::DeviceTrtParams hp;
        hp.omega_plus  = d.omega();
        core::real_t tau_plus = d.tau;
        core::real_t lambda = (d.d() == 2)
            ? core::real_t(0.25)
            : core::real_t(1.0 / 12.0);
        core::real_t tau_minus = core::real_t(0.5)
            + lambda / (tau_plus - core::real_t(0.5));
        hp.omega_minus = core::real_t(1.0) / tau_minus;
        auto* raw = backend::upload_device_params(hp);
        return std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
    }
    if (coll_type == "MRT") {
        backend::DeviceMrtParams hp{};
        int Q = d.q();
        core::real_t s_nu = d.omega();
        auto s_q = [](core::real_t sn) -> core::real_t {
            return core::real_t(8.0) * (core::real_t(2.0) - sn)
                 / (core::real_t(8.0) - sn);
        };
        if (Q >= 9) {
            hp.s[0] = 0;       hp.s[1] = core::real_t(1.19);
            hp.s[2] = core::real_t(1.4);  hp.s[3] = 0;
            hp.s[4] = s_q(s_nu);  hp.s[5] = 0;
            hp.s[6] = s_q(s_nu);  hp.s[7] = s_nu;
            hp.s[8] = s_nu;
        }
        auto* raw = backend::upload_device_params(hp);
        return std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
    }
    if (coll_type == "Cumulant") {
        backend::DeviceCumulantParams hp;
        hp.omega_nu   = d.omega();
        hp.omega_bulk = core::real_t(1.19);
        hp.omega_3    = core::real_t(1.0);
        hp.omega_4    = core::real_t(1.0);
        auto* raw = backend::upload_device_params(hp);
        return std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
    }
    // "Smagorinsky" / "Wale" 已迁移至 combinator (DeviceBgkParams),
    // 由 BGK 分支处理 — Cs/Cw 由组合子类型内嵌。

    // Fallback
    backend::DeviceBgkParams hp;
    hp.omega = d.omega();
    hp.tau   = d.tau;
    auto* raw = backend::upload_device_params(hp);
    return std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
}

/// Re-upload collision parameters to an existing device pointer.
static void reupload_collision_params(
    const std::string& coll_type,
    SimulationAssembly::Distribution& d,
    const SimulationSpec& s,
    LatticeTag lattice_tag,
    void* d_params)
{
    if (coll_type == "BGK" || coll_type == "Regularized"
        || coll_type == "Smagorinsky" || coll_type == "Wale"
        || coll_type == "CentralMoment") {
        backend::DeviceBgkParams hp;
        hp.omega = d.omega();
        hp.tau   = d.tau;
        hp.body_force = s.physics.body_force
            ? *s.physics.body_force
            : core::Vector<core::real_t, 3>{};
        cudaMemcpy(d_params, &hp, sizeof(backend::DeviceBgkParams),
                  cudaMemcpyHostToDevice);
    } else if (coll_type == "TRT") {
        backend::DeviceTrtParams hp;
        hp.omega_plus  = d.omega();
        core::real_t tau_plus = d.tau;
        core::real_t lambda = (d.d() == 2)
            ? core::real_t(0.25)
            : core::real_t(1.0 / 12.0);
        core::real_t tau_minus = core::real_t(0.5)
            + lambda / (tau_plus - core::real_t(0.5));
        hp.omega_minus = core::real_t(1.0) / tau_minus;
        cudaMemcpy(d_params, &hp, sizeof(backend::DeviceTrtParams),
                  cudaMemcpyHostToDevice);
    } else if (coll_type == "MRT") {
        backend::DeviceMrtParams hp{};
        int Q = d.q();
        core::real_t s_nu = d.omega();
        auto s_q = [](core::real_t sn) -> core::real_t {
            return core::real_t(8.0) * (core::real_t(2.0) - sn)
                 / (core::real_t(8.0) - sn);
        };
        if (Q >= 9) {
            hp.s[0] = 0;       hp.s[1] = core::real_t(1.19);
            hp.s[2] = core::real_t(1.4);  hp.s[3] = 0;
            hp.s[4] = s_q(s_nu);  hp.s[5] = 0;
            hp.s[6] = s_q(s_nu);  hp.s[7] = s_nu;
            hp.s[8] = s_nu;
        }
        cudaMemcpy(d_params, &hp, sizeof(backend::DeviceMrtParams),
                  cudaMemcpyHostToDevice);
    } else if (coll_type == "Cumulant") {
        backend::DeviceCumulantParams hp;
        hp.omega_nu   = d.omega();
        hp.omega_bulk = core::real_t(1.19);
        hp.omega_3    = core::real_t(1.0);
        hp.omega_4    = core::real_t(1.0);
        cudaMemcpy(d_params, &hp, sizeof(backend::DeviceCumulantParams),
                  cudaMemcpyHostToDevice);
    }  // "Smagorinsky" / "Wale" 已迁移至 combinator — 由 BGK 分支处理 DeviceBgkParams
}


#endif // OPENCAL_ENABLE_CUDA

static void compile_gpu_setup(CompileContext& ctx)
{
#ifdef OPENCAL_ENABLE_CUDA
    auto& s = ctx.spec;
    auto& sim = ctx.sim;
    auto& idx_lists = *sim.index_lists;

    // ── Upload NeighborOffsets to __constant__ memory ──
    if (s.execution.backend >= Backend::Cuda)
    {
        cudaError_t init_err = cudaSetDevice(0);
        if (init_err != cudaSuccess) {
            OPENCAL_ERROR("cudaSetDevice(0) before gather-offset upload failed: ",
                          cudaGetErrorString(init_err));
        }
        cudaDeviceSynchronize();

        OPENCAL_INFO("GPU backend detected. Computing gather offsets...");
        if (!sim.distributions.empty())
        {
            dispatch_by_lattice(sim.distributions[0].lattice_tag, [&](auto lat)
            {
                using L = typename decltype(lat)::type;
                domain::NeighborOffsets<L> host_offsets =
                    domain::NeighborOffsets<L>::compute(s.grid.Nx, s.grid.Ny, s.grid.Nz);
                OPENCAL_INFO("Uploading gather offsets to GPU constant memory...");
                backend::upload_gather_offsets<L>(host_offsets);
                OPENCAL_INFO("Gather offsets uploaded to GPU.");
            });
        }
        cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
            OPENCAL_ERROR("cudaDeviceSynchronize after gather-offset upload failed: ",
                          cudaGetErrorString(sync_err));
        }
    }

    // ═══ GPU collision sweeps (Backend::Cuda) ═══
    ctx.gpu_boundary_sweeps.clear();
    ctx.gpu_boundary_dispatches.clear();
    ctx.gpu_collision_sweeps.clear();

    if (s.execution.backend == Backend::Cuda)
    {
        int gpu_count = 1;
        {
            auto be = core::get_val_or<int64_t>(*ctx.root_view, "Execution.GpusPerNode", int64_t(1));
            gpu_count = static_cast<int>(be);
        }
        ASSERT_ENSURE(gpu_count >= 1, InvalidArgument,
                      "Execution.GpusPerNode", "GpusPerNode must be >= 1");
        OPENCAL_DEBUG("GPU backend: using ", gpu_count, " GPU(s)");

        using backend::DeviceFieldStorage;
        using backend::DeviceAssembly;

        ctx.gpu_boundary_sweeps.reserve(sim.distributions.size());
        ctx.gpu_boundary_dispatches.reserve(sim.distributions.size());
        ctx.gpu_collision_sweeps.reserve(sim.distributions.size());

        // ── Create DeviceAssemblies ──
        sim.device_assemblies.clear();
        sim.device_assemblies.reserve(static_cast<std::size_t>(gpu_count));
        for (int g = 0; g < gpu_count; ++g) {
            DeviceAssembly asm_;
            asm_.gpu_id = g;
            OPENCAL_DEBUG("GPU backend: creating compute stream for GPU ", g);
            cudaError_t se = cudaSetDevice(g);
            if (se != cudaSuccess) {
                OPENCAL_ERROR("cudaSetDevice(", g, ") failed: ", cudaGetErrorString(se),
                              " — skipping GPU ", g);
                continue;
            }
            cudaError_t err = cudaStreamCreate(&asm_.compute_stream);
            if (err != cudaSuccess) {
                OPENCAL_ERROR("cudaStreamCreate failed for GPU ", g, ": ", cudaGetErrorString(err));
                continue;
            }
            OPENCAL_DEBUG("GPU backend: GPU ", g, " stream created");
            sim.device_assemblies.push_back(std::move(asm_));
        }

        // Upload flag field to device (RAII via CudaDeviceBuffer)
        std::size_t flag_bytes = static_cast<std::size_t>(ctx.num_nodes) * sizeof(uint8_t);
        backend::CudaDeviceBuffer flag_buf(sim.flag_field->data(), flag_bytes);
        uint8_t* d_flags = static_cast<uint8_t*>(flag_buf.release());
        sim.d_flags_guard = std::shared_ptr<uint8_t>(
            d_flags, [](uint8_t* p) { cudaFree(p); });
        OPENCAL_DEBUG("GPU backend: flag field uploaded (", ctx.num_nodes, " nodes)");

        // Track per-distribution GPU state
        struct GpuDistState {
            core::real_t* d_pdf   = nullptr;
            core::real_t* d_macro = nullptr;
            core::real_t* d_force = nullptr;
            std::shared_ptr<void>      d_params;
            std::shared_ptr<uint64_t>  d_err_mask;
            std::shared_ptr<core::Index> d_inner_idx;
            const uint8_t* d_flags = nullptr;
        };

        auto dist_specs = ctx.model.distribution_specs();

        for (int i = 0; i < static_cast<int>(sim.distributions.size()); ++i)
        {
            auto& d = sim.distributions[i];
            if (!d.dynamics) continue;
            auto& spec = dist_specs[i];

            // 所有碰撞类型现在均通过 combinator 路径支持 GPU
            if (spec.collision_type != "BGK" &&
                spec.collision_type != "TRT" &&
                spec.collision_type != "MRT" &&
                spec.collision_type != "Cumulant" &&
                spec.collision_type != "Regularized" &&
                spec.collision_type != "Smagorinsky" &&
                spec.collision_type != "Wale" &&
                spec.collision_type != "CentralMoment")
            {
                OPENCAL_INFO("GPU: collision type '", spec.collision_type,
                             "' not GPU-accelerated; using CPU for '", d.name, "'");
                continue;
            }

            auto nbytes_pdf   = static_cast<std::size_t>(ctx.num_nodes) *
                                static_cast<std::size_t>(d.pdf_storage->num_components()) *
                                sizeof(core::real_t);
            auto nbytes_macro = static_cast<std::size_t>(ctx.num_nodes) * 4 * sizeof(core::real_t);

            // ── Create DeviceDistributions ──
            for (int g = 0; g < gpu_count; ++g) {
                auto& asm_ = sim.device_assemblies[static_cast<std::size_t>(g)];
                cudaSetDevice(asm_.gpu_id);
                auto d_pdf  = DeviceFieldStorage::from_host(*d.pdf_storage, asm_.gpu_id);
                auto d_macro = DeviceFieldStorage::from_host(*d.macro_storage, asm_.gpu_id);
                backend::DeviceDistribution dd(std::move(d_pdf), std::move(d_macro));
                if (d.force_storage) {
                    dd.force_storage = DeviceFieldStorage::from_host(*d.force_storage, asm_.gpu_id);
                }
                asm_.distributions.push_back(std::move(dd));
            }

            // Pin host-side storages (GPU 0 only)
            {
                auto& asm0 = sim.device_assemblies[0];
                asm0.pinned_guards.push_back(
                    backend::PinnedMemoryGuard::pin(*d.pdf_storage));
                asm0.pinned_guards.push_back(
                    backend::PinnedMemoryGuard::pin(*d.macro_storage));
                if (d.force_storage) {
                    asm0.pinned_guards.push_back(
                        backend::PinnedMemoryGuard::pin(*d.force_storage));
                }
            }

            // ── Auxiliary device buffers ──
            std::vector<GpuDistState> gpu_states;
            gpu_states.reserve(static_cast<std::size_t>(gpu_count));

            for (int g = 0; g < gpu_count; ++g) {
                auto& asm_ = sim.device_assemblies[static_cast<std::size_t>(g)];
                auto& dd = asm_.distributions.back();
                GpuDistState st;
                st.d_pdf   = dd.pdf_storage.data();
                st.d_macro = dd.macro_storage.data();
                st.d_force = dd.force_storage ? dd.force_storage->data() : nullptr;
                st.d_flags = d_flags;

                // Collision parameters
                st.d_params = make_collision_params_device(spec.collision_type, d, s);

                // Per-GPU error mask
                uint64_t* d_err_raw = nullptr;
                OPENCAL_CUDA_CHECK(cudaSetDevice(asm_.gpu_id),
                                   "compile/cudaSetDevice for error mask");
                OPENCAL_CUDA_CHECK(cudaMalloc(&d_err_raw, sizeof(uint64_t)),
                                   "compile/cudaMalloc d_err_raw");
                OPENCAL_CUDA_CHECK(cudaMemset(d_err_raw, 0, sizeof(uint64_t)),
                                   "compile/cudaMemset d_err_raw");
                st.d_err_mask = std::shared_ptr<uint64_t>(
                    d_err_raw, [](uint64_t* p) { cudaFree(p); });

                // Inner node index list
                auto inner_nodes = idx_lists.inner_nodes();
                core::Index N_inner = static_cast<core::Index>(inner_nodes.size());
                core::Index* d_indices = nullptr;
                OPENCAL_DEBUG("GPU backend: uploading ", N_inner, " inner node indices to GPU ", asm_.gpu_id);
                OPENCAL_CUDA_CHECK(cudaMalloc(&d_indices, N_inner * sizeof(core::Index)),
                                   "compile/cudaMalloc d_indices");
                OPENCAL_CUDA_CHECK(
                    cudaMemcpy(d_indices, inner_nodes.data(),
                               N_inner * sizeof(core::Index), cudaMemcpyHostToDevice),
                    "compile/cudaMemcpy d_indices");
                st.d_inner_idx = std::shared_ptr<core::Index>(
                    d_indices, [](core::Index* p) { cudaFree(p); });

                gpu_states.push_back(std::move(st));
            }

            // Host-side references
            auto h_pdf   = d.pdf_storage;
            auto h_macro = d.macro_storage;
            auto h_force = d.force_storage;
            auto lattice_tag = d.lattice_tag;
            auto collision   = spec.collision_type;
            std::size_t sz_pdf   = nbytes_pdf;
            std::size_t sz_macro = nbytes_macro;
            core::Index N_total = ctx.num_nodes;
            auto inner_nodes = idx_lists.inner_nodes();
            core::Index N_inner = static_cast<core::Index>(inner_nodes.size());

            OPENCAL_INFO("GPU sweep '", d.name, "': lattice=", lattice_name(lattice_tag),
                         " N_inner=", static_cast<long long>(N_inner));

            // ── Build GpuCollisionSweep ──
            auto gpu_sweep = std::make_shared<backend::GpuCollisionSweep>();
            gpu_sweep->set_dynamics(d.dynamics);
            ctx.gpu_collision_sweeps.push_back(gpu_sweep);

            // Param uploader
            {
                auto coll_type = spec.collision_type;
                auto& d_params_shared = gpu_states[0].d_params;
                auto lt = d.lattice_tag;
                gpu_sweep->set_param_uploader([&d, d_params_shared, &s, coll_type, lt]() {
                    reupload_collision_params(coll_type, d, s, lt, d_params_shared.get());
                });
            }

            // ── Create per-distribution GpuBoundarySweep ──
            auto gpu_boundary_sweep = std::make_shared<backend::GpuBoundarySweep>();
            ctx.gpu_boundary_sweeps.push_back(gpu_boundary_sweep);

            {
                GpuBoundaryDispatch bd;
                bd.lattice_tag  = lattice_tag;
                bd.d_pdf        = gpu_states[0].d_pdf;
                bd.d_macro      = gpu_states[0].d_macro;
                bd.d_flags_ptr  = gpu_states[0].d_flags;
                bd.N_total      = N_total;
                ctx.gpu_boundary_dispatches.push_back(bd);
            }

            // ── Register GPU launchers ──
            std::size_t force_bytes_gpu = 0;
            if (gpu_states[0].d_force)
                force_bytes_gpu = static_cast<std::size_t>(ctx.num_nodes) * 3 * sizeof(core::real_t);

            for (int g = 0; g < gpu_count; ++g) {
                auto& asm_ = sim.device_assemblies[static_cast<std::size_t>(g)];
                auto& st = gpu_states[static_cast<std::size_t>(g)];

                auto launcher = [d_pdf   = st.d_pdf,
                                 d_macro = st.d_macro,
                                 d_force = st.d_force,
                                 d_params = st.d_params,
                                 d_err_mask = st.d_err_mask,
                                 d_inner_idx = st.d_inner_idx,
                                 d_flags = st.d_flags,
                                 h_pdf, h_macro, h_force,
                                 lattice_tag, collision, N_inner, N_total,
                                 sz_pdf, sz_macro, force_bytes_gpu]
                (int parity, void* st_void) {
                    cudaStream_t stream = static_cast<cudaStream_t>(st_void);

                    if (d_force && force_bytes_gpu > 0)
                        cudaMemsetAsync(d_force, 0, force_bytes_gpu, stream);

                    cudaMemsetAsync(d_err_mask.get(), 0, sizeof(uint64_t), stream);

                    backend::launch_gpu_collision(
                        lattice_tag, collision,
                        d_pdf, d_macro, d_force,
                        d_params.get(), d_err_mask.get(),
                        d_inner_idx.get(), N_inner, N_total,
                        parity, stream);

                    cudaError_t sync_err = cudaStreamSynchronize(stream);
                    if (sync_err != cudaSuccess) {
                        OPENCAL_ERROR("GPU stream sync failed: ", cudaGetErrorString(sync_err));
                    }

                    uint64_t host_err = 0;
                    cudaMemcpy(&host_err, d_err_mask.get(), sizeof(uint64_t), cudaMemcpyDeviceToHost);
                    if (host_err) {
                        OPENCAL_ERROR("GPU stability violation at parity ", parity,
                                      ": mask=", host_err);
                    }
                };

                gpu_sweep->add_gpu(std::move(launcher),
                                   static_cast<void*>(asm_.compute_stream));
            }
            if (N_inner > 0)
                sim.scheduler->add_inner_collision(gpu_sweep, "gpu_collision");

            // ── D2H fetch callbacks ──
            {
                auto& fp = gpu_sweep->fetch_policy();
                auto& st0 = gpu_states[0];
                auto stream0 = sim.device_assemblies[0].compute_stream;

                fp.fetch_macro = [d_macro = st0.d_macro,
                                  h_macro, sz_macro, stream0]() {
                    cudaMemcpyAsync(h_macro->data(), d_macro,
                                    sz_macro, cudaMemcpyDeviceToHost, stream0);
                    cudaStreamSynchronize(stream0);
                };

                fp.fetch_pdf = [d_pdf = st0.d_pdf,
                                h_pdf, sz_pdf, stream0]() {
                    cudaMemcpyAsync(h_pdf->data(), d_pdf,
                                    sz_pdf, cudaMemcpyDeviceToHost, stream0);
                    cudaStreamSynchronize(stream0);
                };
            }
        }

        OPENCAL_INFO("GPU sweeps initialized: ", gpu_count, " GPU(s) per node");

        // ── Flush device operations ──
        {
            cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) {
                OPENCAL_ERROR("cudaDeviceSynchronize after GPU compile failed: ",
                              cudaGetErrorString(sync_err));
            }
        }

        // ── Pre-observer D2H trigger ──
        OPENCAL_TRACE("GPU: registering pre-observer D2H callback with ",
                     ctx.gpu_collision_sweeps.size(), " GPU collision sweep(s)");
        sim.scheduler->set_pre_observer_callback(
            [gpu_collision_sweeps = ctx.gpu_collision_sweeps]() {
                bool any_dirty = false;
                bool any_fetched = false;
                int sweep_idx = 0;
                for (auto& sw : gpu_collision_sweeps) {
                    if (!sw) { ++sweep_idx; continue; }
                    auto& fp = sw->fetch_policy();
                    if (fp.macros_dirty) any_dirty = true;
                    bool fetched = fp.fetch_macro_if_needed();
                    if (fetched) any_fetched = true;
                    ++sweep_idx;
                }
                OPENCAL_TRACE("GPU: pre-observer D2H — macros_dirty=", any_dirty,
                             " fetched=", any_fetched);
            });
    }
#endif // OPENCAL_ENABLE_CUDA
}

// ═══ 8. collision sweeps ═══

static void compile_collision_sweeps(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;
    auto& idx_lists = *sim.index_lists;
    auto dist_specs = ctx.model.distribution_specs();

    auto make_sweep = [&](auto &dyn, auto span) -> std::shared_ptr<core::ISweep>
    {
#ifdef OPENCAL_ENABLE_CUDA
        if (s.execution.backend >= Backend::Cuda)
        {
            return std::make_shared<pipeline::BackendDynamicsSweep<backend::CpuSerial>>(dyn, span);
        }
#endif
        if (s.execution.backend == Backend::CpuOmp)
            return std::make_shared<pipeline::BackendDynamicsSweep<backend::CpuOmp>>(dyn, span);
        return std::make_shared<pipeline::BackendDynamicsSweep<backend::CpuSerial>>(dyn, span);
    };

    for (int i = 0; i < static_cast<int>(sim.distributions.size()); ++i)
    {
        auto &d = sim.distributions[i];

        // Create dynamics if not set by init_fields
        if (!d.dynamics)
        {
            if (d.has_macro_fields)
            {
                d.dynamics = core::LatticeFactory::create_fluid_dynamics(
                    d.lattice_tag, dist_specs[i].collision_type,
                    d.pdf_view_any, *d.macro_view, d.omega());
                if (d.has_force_field && d.force_view)
                    d.dynamics->set_force_field(&d.force_view.value());
                // TODO: combinator SGS 参数注入 (Cs, Cw) — 当前使用组合子内嵌默认值
                // 旧 SgsDecorator 路径已迁移; ComposedDynamics 不使用 SgsDecorator
                if (!dist_specs[i].sgs_params.empty()) {
                    OPENCAL_WARN("SGS params in YAML not yet supported for combinator models; using defaults");
                }
            }
            else if (!d.scalar_views.empty())
            {
                auto &fluid_macro = *sim.distributions[0].macro_view;
                auto &scalar = d.scalar_views.begin()->second;
                d.dynamics = core::LatticeFactory::create_scalar_dynamics(
                    d.lattice_tag, dist_specs[i].collision_type,
                    d.pdf_view_any, scalar, fluid_macro, d.omega());
            }
        }

        if (!d.dynamics)
            continue;

#ifdef OPENCAL_ENABLE_CUDA
        bool const use_gpu = (s.execution.backend == Backend::Cuda);
#else
        bool const use_gpu = false;
#endif
        auto fluid_all = idx_lists.fluid();

        if (!use_gpu)
        {
            bool is_primary = (d.lattice_tag == sim.distributions[0].lattice_tag);
            auto inner = idx_lists.inner_nodes();
            auto outer = idx_lists.outer_nodes();

            if (is_primary && !inner.empty() && !outer.empty())
            {
                dispatch_by_lattice(d.lattice_tag, [&](auto lat)
                                    {
                sim.scheduler->add_inner_collision(make_sweep(*d.dynamics, inner));
                sim.scheduler->add_outer_collision(make_sweep(*d.dynamics, outer)); });
            }
            else if (!fluid_all.empty())
            {
                dispatch_by_lattice(d.lattice_tag, [&](auto lat)
                                    { sim.scheduler->add_inner_collision(make_sweep(*d.dynamics, fluid_all)); });
            }
        }
        else
        {
            // GPU handles inner nodes; CPU handles outer nodes (which need
            // bounds-checked / periodic-wrapped neighbor lookup that precomputed
            // gather offsets don't support)
            auto outer = idx_lists.outer_nodes();
            if (!outer.empty())
            {
                dispatch_by_lattice(d.lattice_tag, [&](auto lat)
                                    { sim.scheduler->add_outer_collision(make_sweep(*d.dynamics, outer)); });
            }
        }

        if (d.dynamics->needs_pre_collision_hook() && !fluid_all.empty())
        {
            sim.scheduler->add_pre_collision_sweep(
                std::make_shared<pipeline::PreCollisionSweep>(*d.dynamics, fluid_all));
        }
        if (d.dynamics->needs_post_collision_hook() && !fluid_all.empty())
        {
            sim.scheduler->add_post_collision_sweep(
                std::make_shared<pipeline::PostCollisionSweep>(*d.dynamics, fluid_all));
        }
    }
}

// ═══ 9. Boundaries ═══

static void compile_boundaries(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;
    auto& idx_lists = *sim.index_lists;

    for (const auto &zd : ctx.prep->zones)
    {
        if (zd.boundary_kind.empty())
            continue;

        auto indices = idx_lists.get_nodes(zd.flag_type);
        if (indices.empty())
            continue;

        auto vec = std::vector<core::Index>(indices.begin(), indices.end());

#ifdef OPENCAL_ENABLE_CUDA
        bool use_gpu_boundaries = (s.execution.backend == Backend::Cuda);

        if (use_gpu_boundaries) {
            auto lattice_tag = sim.distributions[0].lattice_tag;
            auto* entry = backend::GpuBoundaryRegistry::instance().find(
                zd.boundary_kind.c_str(), lattice_tag);

            if (entry && !ctx.gpu_boundary_sweeps.empty()) {
                OPENCAL_TRACE("GPU boundary '", zd.boundary_kind, "' zone='", zd.name,
                            "' N=", static_cast<long long>(vec.size()),
                            " flag_type=", static_cast<int>(zd.flag_type),
                            " lattice=", lattice_name(lattice_tag));
                core::Index N = static_cast<core::Index>(vec.size());
                core::Index N_indices = (zd.boundary_kind == "Periodic") ? N * 2 : N;
                core::Index* d_indices = nullptr;
                std::size_t idx_bytes = static_cast<std::size_t>(N_indices) * sizeof(core::Index);
                OPENCAL_CUDA_CHECK(cudaMalloc(&d_indices, idx_bytes),
                                   "boundary/cudaMalloc d_indices");
                OPENCAL_CUDA_CHECK(
                    cudaMemcpy(d_indices, vec.data(),
                               static_cast<std::size_t>(N) * sizeof(core::Index),
                               cudaMemcpyHostToDevice),
                    "boundary/cudaMemcpy d_indices");

                void* d_boundary_params = nullptr;
                bool boundary_params_on_host = false;  // true → use delete; false → cudaFree
                if (zd.boundary_kind == "MovingWall") {
                    // MovingWall kernel receives wall_u BY VALUE (host→device copy by
                    // CUDA runtime).  Velocity must stay in HOST memory so the launcher
                    // can dereference it safely.  Using device memory here would cause
                    // a segfault when the launcher does *vel on the host side.
                    auto* vel = new core::Vector<core::real_t, 3>{
                        static_cast<core::real_t>(zd.velocity[0]),
                        static_cast<core::real_t>(zd.velocity[1]),
                        static_cast<core::real_t>(zd.velocity[2])
                    };
                    d_boundary_params = static_cast<void*>(vel);
                    boundary_params_on_host = true;
                } else if (zd.boundary_kind == "VelocityInlet") {
                    backend::DeviceEquilibriumInletParams hp;
                    hp.rho = zd.density > 0 ? static_cast<core::real_t>(zd.density) : core::real_t(1.0);
                    hp.u[0] = static_cast<core::real_t>(zd.velocity[0]);
                    hp.u[1] = static_cast<core::real_t>(zd.velocity[1]);
                    hp.u[2] = static_cast<core::real_t>(zd.velocity[2]);
                    OPENCAL_CUDA_CHECK(
                        cudaMalloc(&d_boundary_params, sizeof(hp)),
                        "boundary/cudaMalloc VelocityInlet params");
                    OPENCAL_CUDA_CHECK(
                        cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                   cudaMemcpyHostToDevice),
                        "boundary/cudaMemcpy VelocityInlet params");
                } else if (zd.boundary_kind == "ConvectiveOutflow") {
                    backend::DeviceConvectiveOutflowParams hp;
                    core::Index stride = 1;
                    if (zd.wall_axis == 0) stride = 1;
                    else if (zd.wall_axis == 1) stride = s.grid.Nx;
                    else stride = s.grid.Nx * s.grid.Ny;
                    hp.interior_offset = static_cast<core::Index>(zd.wall_dir) * stride;
                    OPENCAL_CUDA_CHECK(
                        cudaMalloc(&d_boundary_params, sizeof(hp)),
                        "boundary/cudaMalloc ConvectiveOutflow params");
                    OPENCAL_CUDA_CHECK(
                        cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                   cudaMemcpyHostToDevice),
                        "boundary/cudaMemcpy ConvectiveOutflow params");
                } else if (zd.boundary_kind == "Pressure_AntiBB") {
                    backend::DeviceAntiBounceBackParams hp;
                    hp.rho = zd.density > 0 ? static_cast<core::real_t>(zd.density) : core::real_t(1.0);
                    OPENCAL_CUDA_CHECK(
                        cudaMalloc(&d_boundary_params, sizeof(hp)),
                        "boundary/cudaMalloc Pressure_AntiBB params");
                    OPENCAL_CUDA_CHECK(
                        cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                   cudaMemcpyHostToDevice),
                        "boundary/cudaMemcpy Pressure_AntiBB params");
                } else if (zd.boundary_kind == "VelocityInlet_NEE") {
                    backend::DeviceNeeInletParams hp;
                    hp.u[0] = static_cast<core::real_t>(zd.velocity[0]);
                    hp.u[1] = static_cast<core::real_t>(zd.velocity[1]);
                    hp.u[2] = static_cast<core::real_t>(zd.velocity[2]);
                    core::Index stride = 1;
                    if (zd.wall_axis == 0) stride = 1;
                    else if (zd.wall_axis == 1) stride = s.grid.Nx;
                    else stride = s.grid.Nx * s.grid.Ny;
                    hp.interior_offset = static_cast<core::Index>(zd.wall_dir) * stride;
                    OPENCAL_CUDA_CHECK(
                        cudaMalloc(&d_boundary_params, sizeof(hp)),
                        "boundary/cudaMalloc VelocityInlet_NEE params");
                    OPENCAL_CUDA_CHECK(
                        cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                   cudaMemcpyHostToDevice),
                        "boundary/cudaMemcpy VelocityInlet_NEE params");
                }

                for (std::size_t di = 0; di < ctx.gpu_boundary_sweeps.size(); ++di) {
                    auto& bs = ctx.gpu_boundary_sweeps[di];
                    auto& bd = ctx.gpu_boundary_dispatches[di];

                    auto d_idx_ptr = std::shared_ptr<core::Index>(
                        d_indices, [](core::Index* p) { cudaFree(p); });
                    auto d_param_ptr = boundary_params_on_host
                        ? std::shared_ptr<void>(
                              d_boundary_params,
                              [](void* p) { delete static_cast<core::Vector<core::real_t, 3>*>(p); })
                        : std::shared_ptr<void>(
                              d_boundary_params, [](void* p) { if (p) cudaFree(p); });

                    bs->add_boundary(
                        [launcher = entry->launcher,
                         d_pdf   = bd.d_pdf,
                         d_macro = bd.d_macro,
                         d_flags_ptr = bd.d_flags_ptr,
                         N_total = bd.N_total,
                         N_idx   = N_indices,
                         d_idx   = d_idx_ptr,
                         d_par   = d_param_ptr]
                        (int parity, void* st_void) {
                            backend::GpuBoundaryLaunchArgs args{};
                            args.d_pdfs    = d_pdf;
                            args.d_macro   = d_macro;
                            args.d_flags   = d_flags_ptr;
                            args.d_indices = d_idx.get();
                            args.N_indices = N_idx;
                            args.N_total   = N_total;
                            args.d_params  = d_par.get();
                            args.d_spatial_field = nullptr;
                            args.parity    = parity;
                            launcher(args, static_cast<cudaStream_t>(st_void));
                        },
                        sim.device_assemblies.empty() ? nullptr
                            : static_cast<void*>(sim.device_assemblies[0].compute_stream));
                }
            } else
            {
                // CPU fallback (Registry miss or no GPU sweeps)
                OPENCAL_TRACE("GPU boundary '", zd.boundary_kind, "' zone='", zd.name,
                            "' → CPU fallback (entry=", (entry ? "yes" : "no"),
                            " sweeps=", ctx.gpu_boundary_sweeps.size(), ")");
                dispatch_by_lattice(sim.distributions[0].lattice_tag, [&](auto lat) {
                    using L = typename decltype(lat)::type;
                    auto& pdfs = sim.distributions[0].pdf_view<L>();
                    auto& macro = *sim.distributions[0].macro_view;
                    auto bc = core::ComponentFactory<core::IBoundaryProcessor,
                        domain::PdfView<L>&, domain::MacroView&,
                        const domain::FlagField&, core::span<const core::Index>,
                        const preprocessing::ZoneDescriptor&,
                        core::Index, core::Index, core::Index
                    >::instance().create(zd.boundary_kind, pdfs, macro,
                                         *sim.flag_field, core::span<const core::Index>(vec.data(), vec.size()),
                                         zd, s.grid.Nx, s.grid.Ny, s.grid.Nz);
                    if (bc)
                        sim.scheduler->add_boundary_sweep(
                            std::make_shared<pipeline::BoundarySweep>(std::move(bc)));
                });
            }
        } else
#endif // OPENCAL_ENABLE_CUDA
        {
            // ── CPU boundary path ──
            dispatch_by_lattice(sim.distributions[0].lattice_tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            auto& pdfs = sim.distributions[0].pdf_view<L>();
            auto& macro = *sim.distributions[0].macro_view;
            auto bc = core::ComponentFactory<core::IBoundaryProcessor,
                domain::PdfView<L>&, domain::MacroView&,
                const domain::FlagField&, core::span<const core::Index>,
                const preprocessing::ZoneDescriptor&,
                core::Index, core::Index, core::Index
            >::instance().create(zd.boundary_kind, pdfs, macro,
                                 *sim.flag_field, core::span<const core::Index>(vec.data(), vec.size()),
                                 zd, s.grid.Nx, s.grid.Ny, s.grid.Nz);
            if (bc)
                sim.scheduler->add_boundary_sweep(
                    std::make_shared<pipeline::BoundarySweep>(std::move(bc)));
            });
        }
    }

#ifdef OPENCAL_ENABLE_CUDA
    // Register GPU boundary sweeps to Scheduler Phase B1
    int gpu_boundary_total = 0;
    for (auto& gbs : ctx.gpu_boundary_sweeps) {
        if (gbs && gbs->count() > 0) {
            sim.scheduler->add_boundary_sweep(gbs, "gpu_boundary");
            gpu_boundary_total += static_cast<int>(gbs->count());
        }
    }
    OPENCAL_TRACE("GPU boundaries registered: sweeps=", ctx.gpu_boundary_sweeps.size(),
                  " total_boundary_ops=", gpu_boundary_total);
#endif
}

// ═══ 10. Observers ═══

static void compile_observers(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;
    auto& idx_lists = *sim.index_lists;

    for (const auto &obs_spec : s.execution.observers)
    {
        core::Index interval = static_cast<core::Index>(
            param_get<int64_t>(obs_spec.params, "interval", int64_t(100)));
        auto path_it = obs_spec.params.find("output_path");
        std::string out_path = (path_it != obs_spec.params.end() && std::holds_alternative<std::string>(path_it->second))
                                   ? std::get<std::string>(path_it->second)
                                   : obs_spec.type + ".csv";

        std::shared_ptr<core::IObserver> obs;
        {
            auto uniq = core::ComponentFactory<core::IObserver>::instance().create(
                obs_spec.type);
            if (uniq) {
                pipeline::ObserverFactoryArgs fargs{
                    obs_spec.params, interval, out_path,
                    sim, s, *ctx.prep, idx_lists,
                    *sim.scheduler  // direct scheduler ref — avoids ODR-layout issues
                };
                uniq->configure(fargs);
                obs = std::shared_ptr<core::IObserver>(std::move(uniq));
            }
        }

        if (!obs && (obs_spec.type == "ForceCoefficients"
                  || obs_spec.type == "MomentumExchangeForce"
                  || obs_spec.type == "MomentumExchange"))
        {
            if (sim.distributions.empty())
            {
                OPENCAL_WARN("Observer '", obs_spec.type, "' requires a distribution — skipping.");
                continue;
            }

            pipeline::ObserverFactoryArgs fargs{
                obs_spec.params, interval, out_path,
                sim, s, *ctx.prep, idx_lists,
                *sim.scheduler  // direct scheduler ref
            };

            dispatch_by_lattice(sim.distributions[0].lattice_tag, [&](auto lat)
            {
                using L = typename decltype(lat)::type;
                if (obs_spec.type == "ForceCoefficients")
                    obs = std::make_shared<observers::ForceCoefficients<L>>();
                else
                    obs = std::make_shared<observers::MomentumExchangeForce<L>>();
                obs->configure(fargs);
            });

            if (obs) {
                OPENCAL_INFO("Observer '", obs_spec.type, "': configured via two-phase init");
            }
        }
        else if (!obs)
        {
            core::ObserverConfig c;
            c.interval = interval;
            c.output_path = out_path;
            obs = core::ComponentFactory<core::IObserver, const core::ObserverConfig &>::instance().create(obs_spec.type, c);
        }

        if (obs) {
            OPENCAL_DEBUG("Observer '", obs_spec.type, "' registered at interval=", interval);
            sim.scheduler->add_observer(std::move(obs), interval);
        } else {
            OPENCAL_WARN("Observer type '", obs_spec.type,
                         "' not found in ComponentFactory — observer will NOT run. "
                         "Check that the observer is registered before compile().");
        }
    }
}

// ═══ 11. Convergence ═══

static void compile_convergence(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;

    if (std::holds_alternative<std::monostate>(s.execution.convergence.config)) return;
    if (sim.distributions.empty() || !sim.distributions[0].macro_view) return;

    std::shared_ptr<core::IObserver> obs;
    core::Index interval = s.execution.convergence.interval;

    std::visit(overloaded{
        [&](const std::monostate&) {
            // convergence disabled
        },
        [&](const AbsoluteConvergence& config) {
            auto cm = std::make_shared<pipeline::ConvergenceMonitor>(
                *sim.distributions[0].macro_view, sim.distributions[0].d(),
                interval, config.tolerance);
            cm->set_warmup_steps(200);
            obs = cm;
            sim.conv_monitor_ = cm;
        },
        [&](const TrendConvergence& config) {
            auto cm = std::make_shared<pipeline::ConvergenceMonitor>(
                *sim.distributions[0].macro_view, sim.distributions[0].d(),
                interval, 1e-6);
            cm->enable_trend_mode(config.factor, 3, config.warmup);
            obs = cm;
            sim.conv_monitor_ = cm;
        },
        [&](const StatisticsConvergence& config) {
            auto fluid_span = ctx.sim.index_lists->fluid();
            if (!fluid_span.empty()) {
                auto sm = std::make_shared<pipeline::StatisticsConvergenceMonitor>(
                    *sim.distributions[0].macro_view,
                    core::span<const core::Index>(fluid_span.data(), fluid_span.size()),
                    interval, config.window_size, config.tolerance);
                obs = sm;
                sim.stats_conv_monitor_ = sm;
            }
        }
    }, s.execution.convergence.config);

    if (obs) {
        sim.scheduler->add_observer(std::move(obs), interval);
    }
}

// ═══ 12. MPI Halo exchange ═══

static void compile_mpi_halo(CompileContext& ctx)
{
#ifdef OPENCAL_ENABLE_MPI
    if (ctx.use_mpi && !ctx.local_domain.blocks.empty()) {
        auto transport = communication::create_transport(ctx.local_domain.blocks);
        auto pack_mode = core::get_val_or<std::string>(*ctx.root_view,
            "Execution.Communication.PdfMode", std::string("FullPdf"));
        auto pack_strat = communication::create_pack_strategy(pack_mode);

        auto halo_xchg = std::make_shared<communication::MpiHaloExchange>();
        halo_xchg->init(std::move(ctx.local_domain), ctx.sim,
                        std::move(transport), std::move(pack_strat));

        ctx.sim.scheduler->set_halo_exchange(
            [halo_xchg](int p) { halo_xchg->begin(p); },
            [halo_xchg]()      { halo_xchg->end(); });
        OPENCAL_INFO_ALL("MPI: halo exchange registered");
    }
#endif
}

// ═══ 13. Diagnostic dashboard ═══

static void compile_diagnostics(const CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;

    OPENCAL_INFO("── Diagnostic Dashboard ──");
    OPENCAL_INFO("  Grid: ", static_cast<long long>(s.grid.Nx), " × ",
                 static_cast<long long>(s.grid.Ny), " × ",
                 static_cast<long long>(s.grid.Nz),
                 "  nodes=", static_cast<long long>(ctx.num_nodes));
    OPENCAL_INFO("  Distributions: ", static_cast<int>(sim.distributions.size()));
    for (const auto &d : sim.distributions)
    {
        OPENCAL_INFO("    [", d.name, "] ", lattice_name(d.lattice_tag),
                     " macro=", d.has_macro_fields, " force=", d.has_force_field,
                     " tau=", d.tau, " omega=", d.omega());
    }
    OPENCAL_INFO("  Dx = ", s.grid.dx[0]);
    if (s.physics.L_lb.has_value())
    {
        OPENCAL_INFO("  L_lb = ", *s.physics.L_lb,
                     "  Re = ", *s.physics.Re,
                     "  u_lbm = ", *s.physics.u_lbm);
        core::real_t nu_lb = (s.physics.tau - core::real_t(0.5)) / core::real_t(3.0);
        OPENCAL_INFO("  nu_lb = ", nu_lb,
                     "  tau = ", s.physics.tau,
                     "  omega = ", s.physics.omega());
    }
    else
    {
        OPENCAL_INFO("  tau = ", s.physics.tau,
                     "  omega = ", s.physics.omega(),
                     "  (Nu direct)");
    }
    OPENCAL_INFO("──────────────────────────────");
}

} // anonymous namespace

// ============================================================================
//  run() 
// ============================================================================

    void Simulation::run()
    {
        namespace fs = std::filesystem;
        fs::create_directories(output_dir_);
        init_lbm_logger(output_dir_ + "/" + spec_.name + ".log");
        OPENCAL_INFO("=== Case: ", spec_.name, " ===");

        auto sim = compile();
        auto &s = spec_;
        core::Index max_steps = static_cast<core::Index>(s.execution.max_steps);
        core::Index log_interval = static_cast<core::Index>(s.execution.log_interval);
        core::Index step = 0;

        observers::ObserverOutput obs_out(output_dir_);
        obs_out.register_vti("field");

        OPENCAL_INFO("Starting main loop: ", static_cast<long long>(max_steps),
                     " steps, log every ", static_cast<long long>(log_interval));
        for (; step < max_steps; ++step)
        {
            sim.scheduler->execute_step();

            // Convergence / divergence decisions are globally consistent:
            // both StatisticsConvergenceMonitor and ConvergenceMonitor
            // compute their metrics via MPI_Allreduce (global_sum /
            // global_max / global_lor), so has_converged() and
            // has_diverged() return the same value on every rank.
            // No rank can exit the loop while others continue → no
            // deadlock in subsequent halo exchanges.

            if (sim.has_diverged())
            {
                OPENCAL_ERROR("DIVERGED at step ", static_cast<long long>(step));
                sim.timer.report(sim.index_lists ? sim.index_lists->fluid().size() : core::Index{0}, step);
                return;
            }
            if (sim.has_converged())
            {
                if (sim.stats_conv_monitor_)
                    OPENCAL_INFO("Converged at step ", static_cast<long long>(step),
                                 ", σ/E: ", sim.stats_relative_std());
                else
                    OPENCAL_INFO("Converged at step ", static_cast<long long>(step),
                                 ", residual: ", sim.residual());
                break;
            }
            if (step % log_interval == 0)
            {
                if (s.step_callback && !sim.distributions.empty() && sim.distributions[0].macro_view)
                    s.step_callback(step, *sim.distributions[0].macro_view, obs_out);
                if (sim.distributions[0].macro_view)
                    obs_out.write_vti_snapshot("field", sim, step);
            }
        }

        // Write manifest at end of simulation
        if (!sim.distributions.empty() && sim.distributions[0].macro_view)
        {
            auto &mv = *sim.distributions[0].macro_view;
            obs_out.write_manifest(mv.nx(), mv.ny(), mv.nz());
        }

        sim.timer.report(sim.index_lists ? sim.index_lists->fluid().size() : core::Index{0}, step);
        OPENCAL_INFO("Simulation '", s.name, "' finished at step ", static_cast<long long>(step));
    }

    ExecutionSpec ExecutionSpec::from_view(cfg::View root_view)
    {
        ExecutionSpec e;
        e.max_steps = core::get_val_or<int64_t>(root_view, "Execution.MaxSteps", e.max_steps);
        e.log_interval = core::get_val_or<int64_t>(root_view, "Execution.LogInterval", e.log_interval);
        e.stability_check_interval = core::get_val_or<int64_t>(root_view,
            "Execution.Communication.StabilityCheckInterval", e.stability_check_interval);
        {
            auto be = core::get_val_or<std::string>(root_view, "Execution.Backend", "CpuSerial");
            if (be == "CpuOmp")
                e.backend = Backend::CpuOmp;
            else if (be == "Cuda")
                e.backend = Backend::Cuda;
            else
                e.backend = Backend::CpuSerial;
        }
        if (auto cv = root_view.lookup("Execution.Convergence"))
        {
            const auto &cv_val = cv.value();
            bool enabled = core::get_val_or<bool>(cv_val, "Enabled", true);
            if (!enabled)
            {
                e.convergence.config = std::monostate{};
            }
            else
            {
                e.convergence.interval = static_cast<core::Index>(
                    core::get_val_or<int64_t>(cv_val, "Interval", 100));

                std::string mode = core::get_val_or<std::string>(cv_val, "Mode", "Absolute");
                if (mode == "Statistics")
                {
                    e.convergence.config = StatisticsConvergence{
                        static_cast<core::Index>(core::get_val_or<int64_t>(cv_val, "WindowSize", 20)),
                        core::get_val_or<core::real_t>(cv_val, "Tolerance", 1e-5)};
                }
                else if (mode == "Trend")
                {
                    e.convergence.config = TrendConvergence{
                        core::get_val_or<core::real_t>(cv_val, "Factor", 0.1),
                        static_cast<core::Index>(core::get_val_or<int64_t>(cv_val, "Warmup", 200))};
                }
                else
                {
                    e.convergence.config = AbsoluteConvergence{
                        core::get_val_or<core::real_t>(cv_val, "Tolerance", 1e-6)};
                }
            }
        }
        if (auto obs_view = root_view.lookup("Execution.Observers"))
        {
            if (auto obs_arr = obs_view->array_view())
            {
                for (size_t i = 0; i < obs_arr->size(); ++i)
                {
                    auto ov = root_view.lookup("Execution.Observers")->at(i);
                    if (!ov)
                        continue;
                    ComponentSpec cs;
                    cs.type = core::get_val_or<std::string>(ov.value(), "type", std::string{});
                    if (cs.type.empty())
                        continue;
                    cs.params["interval"] = core::get_val_or<int64_t>(ov.value(), "interval", int64_t(100));
                    cs.params["output_path"] = core::get_val_or<std::string>(ov.value(), "output_path", cs.type + ".csv");

                    // ── Parse observer-specific YAML params ─────────────────
                    if (cs.type == "ForceCoefficients" || cs.type == "MomentumExchangeForce")
                    {
                        if (auto fd_view = ov.value().lookup("flow_dir"))
                        {
                            auto arr = fd_view->array_view();
                            if (arr && arr->size() >= 3)
                            {
                                static const char* flow_keys[] = {"flow_dir_x", "flow_dir_y", "flow_dir_z"};
                                for (size_t j = 0; j < 3; ++j)
                                {
                                    auto child = fd_view->at(j);
                                    cs.params[flow_keys[j]] = child
                                        ? core::get_val_or<double>(child.value(), 0.0)
                                        : double(0.0);
                                }
                            }
                        }
                        if (auto v = ov.value().lookup("ref_area"))
                            cs.params["ref_area"] = core::get_val_or<double>(v.value(), 1.0);
                        if (auto v = ov.value().lookup("ref_velocity"))
                            cs.params["ref_velocity"] = core::get_val_or<double>(v.value(), 1.0);
                    }
                    else if (cs.type == "StrouhalNumber")
                    {
                        if (auto v = ov.value().lookup("ref_length"))
                            cs.params["ref_length"] = core::get_val_or<double>(v.value(), 1.0);
                        if (auto v = ov.value().lookup("ref_velocity"))
                            cs.params["ref_velocity"] = core::get_val_or<double>(v.value(), 1.0);
                        if (auto v = ov.value().lookup("window_size"))
                            cs.params["window_size"] = core::get_val_or<int64_t>(v.value(), int64_t(500));
                    }
                    else if (cs.type == "TimeAveragedField")
                    {
                        if (auto v = ov.value().lookup("start_step"))
                            cs.params["start_step"] = core::get_val_or<int64_t>(v.value(), int64_t(1000));
                    }
                    // ── End observer-specific params ────────────────────────
                    e.observers.push_back(std::move(cs));
                }
            }
        }
        return e;
    }

} // namespace opencal
