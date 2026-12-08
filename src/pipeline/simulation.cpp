#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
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
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>
#include <OpenCAL/decomposition/greedy_balancer.hpp>
#include <OpenCAL/decomposition/load_balancer.hpp>
#include <OpenCAL/boundaries/boundary_condition_registry.hpp>
#include <OpenCAL/pipeline/case_setup.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/step_loop.hpp>
#include <OpenCAL/pipeline/local_domain.hpp>
#include <OpenCAL/pipeline/convergence_monitor.hpp>
#include <OpenCAL/pipeline/statistics_convergence_monitor.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/model_sweep_registry.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/pipeline/observer_factory_args.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>
#include <OpenCAL/representation/moment/view.hpp>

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
    /// Immutable global domain description — constructed once during compile_mpi_decomposition,
    /// consumed by compile_classify_and_build (classify_points) and BlockForest::set_global_grid.
    GridSpec global_domain{};
    communication::MpiBlockInfo my_block_info;
    pipeline::LocalDomain local_domain;
    std::vector<communication::MpiBlockInfo> all_mpi_blocks;
    // Physical FlagField (built from global FlagField + MPI decomposition).
    // Consumed by compile_classify_and_build().
    domain::FlagField physical_flag_field{0};

    // GridClassifier outputs (consumed by later compilation phases)
    std::vector<core::Index> ghost_sync_map;
    std::vector<domain::PointClass> point_classes;

    std::vector<core::Index> mpi_physical_boundaries;

    // Material data (consumed from Simulation members)
    std::vector<int16_t>& material_ids;
    MaterialTable& material_table;

    // The assembly being built (reference to compile() local — avoids
    // dangling pointer when MpiHaloExchange stores &sim)
    SimulationAssembly& sim;

    // Blocks allocated from the model definition; retained for cold-path
    // scheme configuration.
    pipeline::BlockMap model_blocks;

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

        const std::string representation_name =
            core::get_val_or<std::string>(root_view, "Physics.Representation", "Pdf");
        const std::string scheme_name =
            core::get_val_or<std::string>(root_view, "Physics.Scheme", "Pull");

        core::RepresentationKind representation = core::RepresentationKind::Pdf;
        if (representation_name == "Moment") {
            representation = core::RepresentationKind::Moment;
        } else {
            ASSERT_ENSURE(representation_name == "Pdf", ConfigValidationFailed,
                          "Physics.Representation",
                          "Unknown representation: " + representation_name);
        }

        pipeline::SchemeKind scheme = pipeline::SchemeKind::Pull;
        try {
            scheme = pipeline::scheme_kind_from_string(scheme_name);
        } catch (const std::invalid_argument &error) {
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Scheme",
                          error.what());
        }

        ASSERT_ENSURE(pipeline::is_combination_supported(representation, scheme),
                      ConfigValidationFailed,
                      "Physics.Representation/Physics.Scheme",
                      "Representation and scheme are incompatible");

        OPENCAL_INFO("Physics model: ", model->name());

        // 3. Case front-end: grid, execution and initial condition.
        Simulation sim;
        sim.spec_.name = name;
        sim.spec_.representation = representation;
        sim.spec_.scheme = pipeline::to_string(scheme);
        sim.output_dir_ = output_dir;
        sim.root_view_ = root_view;

        auto setup = build_case_setup(root_view, name);
        sim.spec_.grid = std::move(setup.grid);
        sim.spec_.execution = std::move(setup.execution);
        sim.spec_.init = std::move(setup.init);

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

        // Grid, zones and node classification are shared by every
        // representation, so preprocessing always runs first.
        compile_preprocessing(ctx);
        compile_materials(ctx);

        // The driver is representation-agnostic: it advances whatever scheme
        // the registry returns.
        sim.driver = std::make_unique<pipeline::Driver>();

        // The registry owns scheme construction (and the lowering phases a
        // representation needs), so compile() itself has a single path.
        const cfg::View root = root_view_ ? *root_view_ : cfg::View{nullptr};
        const pipeline::SchemeKind kind =
            pipeline::scheme_kind_from_string(spec_.scheme);
        pipeline::SchemeBuildContext build_ctx{
            spec_, root, *model_, *ctx.prep, sim, output_dir_, &ctx};
        auto build = pipeline::create_scheme(
            spec_.representation, kind, build_ctx);
        sim.scheme = std::move(build.scheme);
        for (auto &observer : build.observers)
            sim.driver->add_observer(std::move(observer));

        OPENCAL_INFO("Compilation complete: '", spec_.name, "'");
        return sim;
    }

namespace {

/// Distribution (PDF) lowering: the phase sequence the PDF representation
/// needs.  Registered as the Pdf/Pull scheme builder so compile() never
/// branches on the representation.
pipeline::SchemeBuildResult assemble_pdf_scheme(CompileContext& ctx)
{
    auto& sim = ctx.sim;

    auto pdf = std::make_shared<scheme::PdfScheme>(
        sim.driver->perf_registry());
    sim.scheme = pdf;
    sim.pdf_scheme = pdf.get();

    compile_mpi_decomposition(ctx);
    pdf->set_mpi_enabled(ctx.use_mpi);
    pdf->set_stability_check_interval(
        static_cast<core::Index>(ctx.spec.execution.stability_check_interval));
    compile_mpi_local_data(ctx);
    compile_assembly_base(ctx);
    compile_storage_and_init(ctx);
    compile_classify_and_build(ctx);  // Must run after storage_and_init:
                                     // needs sim.distributions for build_inner_outer
    compile_collision_sweeps(ctx);   // Must run before compile_gpu_setup:
                                     // GPU sweeps need d.scheme != nullptr
    ctx.model.configure_schemes(sim, ctx.model_blocks);
    apply_interactions(sim, ctx.model.coupling_specs());
    compile_gpu_setup(ctx);

    // Mixture velocity (lazy — only when >= 2 fluid distributions)
    if (sim.fluid_count() >= 2)
    {
        sim.mixture_velocity_storage =
            std::make_shared<domain::FieldStorage>(ctx.num_nodes, 4);
        sim.mixture_velocity.emplace(
            *sim.mixture_velocity_storage,
            ctx.spec.grid.Nx, ctx.spec.grid.Ny, ctx.spec.grid.Nz,
            ctx.spec.grid.per_x, ctx.spec.grid.per_y, ctx.spec.grid.per_z);
    }

    compile_boundaries(ctx);
    // Model-declared sweeps are built by their cold-path registry and
    // appended to the phase named in each spec.
    pipeline::create_model_sweeps(sim, ctx.model.sweep_specs());
    compile_observers(ctx);
    compile_convergence(ctx);
    compile_mpi_halo(ctx);
    compile_diagnostics(ctx);

    pipeline::SchemeBuildResult result;
    result.scheme = pdf;
    return result;
}

} // anonymous namespace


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
                m.phase_value  = read_num("phase_value");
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

static void compile_mpi_decomposition(CompileContext& ctx)
{
    auto& s = ctx.spec;
    ctx.global_domain.Nx = ctx.Nx; ctx.global_domain.Ny = ctx.Ny; ctx.global_domain.Nz = ctx.Nz;
    ctx.global_domain.per_x = s.grid.per_x; ctx.global_domain.per_y = s.grid.per_y; ctx.global_domain.per_z = s.grid.per_z;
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
                ctx.global_domain.Nx, ctx.global_domain.Ny, ctx.global_domain.Nz, bspec);

            // 1a. Propagate the immutable global domain into BlockForest.
            forest.set_global_grid(ctx.global_domain);

            // 2. Create load balancer
            using BalancerRegistry =
                core::Registry<std::string,
                               std::unique_ptr<decomposition::ILoadBalancer>>;
            auto balancer = BalancerRegistry::instance().try_create(assign_mode_str);
            if (!balancer) {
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

static void compile_mpi_local_data(CompileContext& ctx)
{
    domain::FlagField local_flag_field(ctx.num_nodes);
    std::vector<int16_t> local_material_ids(ctx.num_nodes, 0);

    if (ctx.use_mpi) {
        // Construct BlockDomain from MpiBlockInfo — single source of truth
        // for all spatial topology (replaces the 6 manually extracted fields).
        domain::BlockDomain block = ctx.my_block_info.block;
        for (core::Index local_idx = 0; local_idx < ctx.num_nodes; ++local_idx) {
            int gx, gy, gz;
            bool in_global = block.local_to_global_wrapped(local_idx, ctx.global_domain, gx, gy, gz);

            if (in_global) {
                core::Index global_idx = domain::BlockDomain::global_index(
                    gx, gy, gz, ctx.global_domain.Nx, ctx.global_domain.Ny);
                local_flag_field.set_flag(local_idx, ctx.prep->flag_field.get_flag(global_idx));
                local_material_ids[local_idx] = ctx.material_ids[global_idx];
            } else {
                local_flag_field.set_flag(local_idx, core::NodeFlag::SOLID_BOUNCE_BACK);
                local_material_ids[local_idx] = 0; // Default material
            }
        }
    } else {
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

// ═══ 7. GridClassifier — unified point classification + inner/outer ═══

static void compile_classify_and_build(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;

    OPENCAL_INFO("GridClassifier: classifying ", ctx.num_nodes, " nodes...");

    // ── Stage 1: classify every allocated node ──
    // BlockDomain is the single source of truth for local dimensions, halos,
    // offsets, and per_* — no separate GridSpec or MpiBlockInfo needed.
    domain::BlockDomain classify_block = ctx.use_mpi
        ? ctx.my_block_info.block
        : domain::BlockDomain(0, ctx.Nx, ctx.Ny, ctx.Nz, /*halo=*/0);
    // Non-MPI block needs periodicity set from global config
    if (!ctx.use_mpi) {
        classify_block.set_periodicity(ctx.global_domain.per_x,
                                       ctx.global_domain.per_y,
                                       ctx.global_domain.per_z);
    }
    auto classify_result = domain::GridClassifier::classify_points(
        classify_block, ctx.physical_flag_field, ctx.global_domain);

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

    // ── MPI: Register physical-boundary halo sweeps ──
    // OutOfDomainFillSweep fills ghost cells on physical (non-MPI)
    // boundaries by copying from adjacent FLUID neighbours.  Must run
    // after sim.flag_field is set (above) and after distributions exist.
#ifdef OPENCAL_ENABLE_MPI
    if (ctx.use_mpi) {
        ctx.mpi_physical_boundaries.clear();
        for (core::Index idx = 0; idx < ctx.num_nodes; ++idx) {
            if (ctx.point_classes[idx] == domain::PointClass::OutOfDomain) {
                ctx.mpi_physical_boundaries.push_back(idx);
            }
        }

        if (!ctx.mpi_physical_boundaries.empty()) {
            OPENCAL_INFO_ALL("MPI: registering OutOfDomainFillSweep for ",
                             ctx.mpi_physical_boundaries.size(),
                             " physical boundary halo cells");
            for (auto& d : sim.distributions) {
                dispatch_by_lattice(d.lattice_tag, [&](auto lat) {
                    using L = typename decltype(lat)::type;
                    auto sweep = std::make_shared<domain::OutOfDomainFillSweep<L>>(
                        d.template pdf_view<L>(),
                        core::span<const core::Index>(ctx.mpi_physical_boundaries.data(), ctx.mpi_physical_boundaries.size()),
                        sim.flag_field
                    );
                    sim.pdf_scheme->add_post_collision_sweep(std::move(sweep));
                });
            }
        }
    }
#endif
}

// ═══ 5. Assembly base ═══ (was after GridClassifier; now before — no dependency on it)

static void compile_assembly_base(CompileContext& ctx)
{
    ctx.sim.material_ids = std::move(ctx.material_ids);
    ctx.sim.material_table = std::move(ctx.material_table);
    OPENCAL_INFO("Assembly base created.");
}

// ═══ 6. Storage allocation + PDF init ═══

// Apply a non-default InitialCondition after the model has allocated and
// initialised its fields.  "Equilibrium" is handled by the model itself.
static void apply_initial_condition(SimulationAssembly& sim, const SimulationSpec& s)
{
    const std::string& type = s.init.type;
    if (type.empty() || type == "Equilibrium")
        return;

    const bool taylor_green = type == "TaylorGreenVortex";
    const bool uniform_flow = type == "UniformFlow";
    if (!taylor_green && !uniform_flow)
    {
        OPENCAL_WARN("Unknown InitialCondition type '", type, "' — keeping equilibrium");
        return;
    }

    const double u0 = core::get_val_or<double>(s.init.config, "u0", 0.05);
    const core::real_t dx = s.grid.dx[0];
    const core::real_t dy = s.grid.dx[1];
    const double Lx = static_cast<double>(s.grid.Nx) * static_cast<double>(dx);
    const double Ly = static_cast<double>(s.grid.Ny) * static_cast<double>(dy);
    const double kx = 2.0 * 3.14159265358979323846 / std::max(Lx, 1e-30);
    const double ky = 2.0 * 3.14159265358979323846 / std::max(Ly, 1e-30);
    const core::real_t rho0 = core::RHO_0;

    // UniformFlow: prescribed velocity with an optional transverse perturbation
    // expressed in lattice units — uy += amplitude * sin(wavenumber * y_index).
    const core::Vector<core::real_t, 3> uniform_velocity =
        core::get_vec_or<core::real_t, 3>(s.init.config, "velocity",
                                          core::Vector<core::real_t, 3>{});
    const double perturbation_amplitude =
        core::get_val_or<double>(s.init.config, "perturbation_amplitude", 0.0);
    const double perturbation_wavenumber =
        core::get_val_or<double>(s.init.config, "perturbation_wavenumber", 0.0);

    for (auto& d : sim.distributions)
    {
        if (!d.has_macro_fields || !d.macro_view)
            continue;
        dispatch_by_lattice(d.lattice_tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            auto& pdfs = d.pdf_view<L>();
            auto& macro = *d.macro_view;
            const core::Index N = sim.nx * sim.ny * sim.nz;
            const core::Index QN = static_cast<core::Index>(L::Q) * N;
            core::real_t* base = pdfs.data();

            for (core::Index z = 0; z < sim.nz; ++z)
                for (core::Index y = 0; y < sim.ny; ++y)
                    for (core::Index x = 0; x < sim.nx; ++x)
                    {
                        const core::Index idx = x + sim.nx * (y + sim.ny * z);
                        const double xp = static_cast<double>(s.grid.domain_min[0] +
                                                             (static_cast<double>(x) + 0.5) * dx);
                        const double yp = static_cast<double>(s.grid.domain_min[1] +
                                                             (static_cast<double>(y) + 0.5) * dy);
                        core::Vector<core::real_t, L::D> u{};
                        if (taylor_green)
                        {
                            u[0] = static_cast<core::real_t>(u0 * std::sin(kx * xp) * std::cos(ky * yp));
                            if constexpr (L::D >= 2)
                                u[1] = static_cast<core::real_t>(-u0 * std::cos(kx * xp) * std::sin(ky * yp));
                        }
                        else
                        {
                            for (int d = 0; d < L::D && d < 3; ++d)
                                u[d] = uniform_velocity[d];
                            if constexpr (L::D >= 2)
                                u[1] += static_cast<core::real_t>(
                                    perturbation_amplitude *
                                    std::sin(perturbation_wavenumber *
                                             static_cast<double>(y)));
                        }
                        macro.rho(idx) = rho0;
                        macro.set_velocity<L::D>(idx, u);
                        for (int q = 0; q < L::Q; ++q)
                        {
                            const core::real_t feq = dynamics::compute_feq<L>(q, rho0, u);
                            base[0 * QN + static_cast<core::Index>(q) * N + idx] = feq;
                            base[1 * QN + static_cast<core::Index>(q) * N + idx] = feq;
                        }
                    }
        });
    }
    if (taylor_green)
        OPENCAL_INFO("Applied InitialCondition: TaylorGreenVortex (u0=", u0, ")");
    else
        OPENCAL_INFO("Applied InitialCondition: UniformFlow (u=",
                     uniform_velocity[0], ",", uniform_velocity[1],
                     ",", uniform_velocity[2], ", perturbation_amplitude=",
                     perturbation_amplitude, ")");
}

static void compile_storage_and_init(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;

    // ── Effective periodicity ──
    bool eff_per_x = s.grid.per_x;
    bool eff_per_y = s.grid.per_y;
    bool eff_per_z = s.grid.per_z;
    if (ctx.use_mpi) {
        auto bd = ctx.my_block_info.block;
        if (bd.halo_x() > 0) eff_per_x = false;
        if (bd.halo_y() > 0) eff_per_y = false;
        if (bd.halo_z() > 0) eff_per_z = false;
    }

    // ── Set grid context on assembly (used by add_*_distribution factories) ──
    sim.nx = ctx.Nx; sim.ny = ctx.Ny; sim.nz = ctx.Nz;
    sim.per_x = eff_per_x; sim.per_y = eff_per_y; sim.per_z = eff_per_z;

    // ── Pipeline allocates what the model declared, then the model writes
    //    initial values and binds channels into the returned blocks. ──
    OPENCAL_INFO("Initializing fields via model...");
    ctx.model_blocks = pipeline::StateFactory::create(sim, ctx.model.definition());
    ctx.model.initialize_fields(sim, ctx.model_blocks, s, ctx.prep->zones, /*sdf*/ nullptr);
    OPENCAL_INFO("Storage allocated: ", sim.distributions.size(), " distribution(s).");

    apply_initial_condition(sim, s);

    // ── Register force fields with scheduler ──
    for (auto& d : sim.distributions) {
        if (d.has_force_field && d.force_view)
            sim.pdf_scheme->add_force_field(*d.force_view);
    }

    // ── MPI: OutOfDomainFillSweep registration moved to ──
    // compile_classify_and_build (needs sim.flag_field from GridClassifier).
}

// ═══ 8. GPU setup (gather offsets + collision sweeps) ═══

#ifdef OPENCAL_ENABLE_CUDA

/// Body force advertised by the distribution's PDF scheme (zero otherwise).
static core::Vector<core::real_t, 3>
scheme_body_force(const SimulationAssembly::Distribution& d)
{
    if (auto* pdf = dynamic_cast<const opencal::scheme::IPdfScheme*>(d.scheme.get()))
        return pdf->body_force();
    return {};
}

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
        hp.body_force = scheme_body_force(d);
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
        hp.body_force = scheme_body_force(d);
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
                    domain::NeighborOffsets<L>::compute(ctx.Nx, ctx.Ny, ctx.Nz);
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
            if (!d.scheme) continue;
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
                                static_cast<std::size_t>(d.pdf_storage()->num_components()) *
                                sizeof(core::real_t);
            auto nbytes_macro = static_cast<std::size_t>(ctx.num_nodes) * 4 * sizeof(core::real_t);

            // ── Create DeviceDistributions ──
            for (int g = 0; g < gpu_count; ++g) {
                auto& asm_ = sim.device_assemblies[static_cast<std::size_t>(g)];
                cudaSetDevice(asm_.gpu_id);
                auto d_pdf  = DeviceFieldStorage::from_host(*d.pdf_storage(), asm_.gpu_id);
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
                    backend::PinnedMemoryGuard::pin(*d.pdf_storage()));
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
            auto h_pdf   = d.pdf_storage();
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
            gpu_sweep->set_scheme(d.scheme);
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
                sim.pdf_scheme->add_inner_collision(gpu_sweep, "gpu_collision");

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
        sim.driver->set_pre_observer_callback(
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

// ═══ 9. collision sweeps ═══

static void compile_collision_sweeps(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;
    auto& idx_lists = *sim.index_lists;

    auto make_sweep = [&](core::IStepScheme &step, auto span) -> std::shared_ptr<core::ISweep>
    {
        auto kind = backend::BackendKind::CpuSerial;
        if (s.execution.backend == Backend::CpuOmp)
            kind = backend::BackendKind::CpuOmp;
        if (auto* pdf = dynamic_cast<scheme::IPdfScheme*>(&step))
            pdf->set_backend(kind);
        return std::make_shared<pipeline::DynamicsSweep>(step, span);
    };

    for (int i = 0; i < static_cast<int>(sim.distributions.size()); ++i)
    {
        auto &d = sim.distributions[i];

        // Build the update scheme if the model did not install one.  A block
        // that carries scalar fields is a scalar block even when it also has a
        // macro view (phase-field), so test it first.
        if (!d.scheme)
        {
            if (!d.scalar_views.empty())
            {
                auto &fluid_macro = *sim.distributions[0].macro_view;
                auto &scalar = d.scalar_views.begin()->second;
                d.scheme = dynamics::create_scalar_scheme(
                    d.lattice_tag, d.collision_type,
                    d.pdf_view_any(), scalar,
                    d.macro_view ? &*d.macro_view : nullptr,
                    fluid_macro, d.omega());
                if (auto* pdf = dynamic_cast<scheme::IPdfScheme*>(d.scheme.get())) {
                    if (d.has_force_field && d.force_view)
                        pdf->set_force_field(&d.force_view.value());
                    pdf->set_channels(&d.channels);
                }
            }
            else if (d.has_macro_fields)
            {
                d.scheme = dynamics::create_fluid_scheme(
                    d.lattice_tag, d.collision_type,
                    d.pdf_view_any(), *d.macro_view, d.omega());
                if (auto* pdf = dynamic_cast<scheme::IPdfScheme*>(d.scheme.get()))
                {
                    if (d.has_force_field && d.force_view)
                        pdf->set_force_field(&d.force_view.value());
                    // Connect ChannelStorage (for ZCS m^(φC)/∇ρ, scalar advection, etc.)
                    pdf->set_channels(&d.channels);
                }
            }
        }

        // Configure the collision operator from YAML (body force, SGS constants).
        if (auto* pdf = dynamic_cast<scheme::IPdfScheme*>(d.scheme.get()))
            pdf->configure(ctx.model.physics_config());

        if (!d.scheme)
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
                sim.pdf_scheme->add_inner_collision(make_sweep(*d.scheme, inner));
                sim.pdf_scheme->add_outer_collision(make_sweep(*d.scheme, outer)); });
            }
            else if (!fluid_all.empty())
            {
                dispatch_by_lattice(d.lattice_tag, [&](auto lat)
                                    { sim.pdf_scheme->add_inner_collision(make_sweep(*d.scheme, fluid_all)); });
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
                                    { sim.pdf_scheme->add_outer_collision(make_sweep(*d.scheme, outer)); });
            }
        }
    }
}

// ═══ 10. Boundaries ═══

static void compile_boundaries(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;
    auto& idx_lists = *sim.index_lists;

    for (const auto &zd : ctx.prep->zones)
    {
        if (zd.boundary_kind.empty())
            continue;

        boundaries::validate_boundary_name(s.representation, s.scheme,
                                           zd.boundary_kind);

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
                    else if (zd.wall_axis == 1) stride = ctx.Nx;
                    else stride = ctx.Nx * ctx.Ny;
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
                    else if (zd.wall_axis == 1) stride = ctx.Nx;
                    else stride = ctx.Nx * ctx.Ny;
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
                    using BoundaryConditionRegistry = core::Registry<
                        std::string,
                        std::unique_ptr<opencal::boundaries::DistributionBoundaryCondition>,
                        opencal::representation::pdf::PdfView<L>&,
                        opencal::representation::pdf::MacroView&,
                        const domain::FlagField&, core::span<const core::Index>,
                        const preprocessing::ZoneDescriptor&,
                        core::Index, core::Index, core::Index>;
                    auto bc = BoundaryConditionRegistry::instance().try_create(
                        zd.boundary_kind, pdfs, macro,
                        *sim.flag_field,
                        core::span<const core::Index>(vec.data(), vec.size()),
                        zd, ctx.Nx, ctx.Ny, ctx.Nz);
                    if (bc)
                        sim.pdf_scheme->add_boundary_sweep(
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
            using BoundaryConditionRegistry = core::Registry<
                std::string,
                std::unique_ptr<opencal::boundaries::DistributionBoundaryCondition>,
                opencal::representation::pdf::PdfView<L>&,
                opencal::representation::pdf::MacroView&,
                const domain::FlagField&, core::span<const core::Index>,
                const preprocessing::ZoneDescriptor&,
                core::Index, core::Index, core::Index>;
            auto bc = BoundaryConditionRegistry::instance().try_create(
                zd.boundary_kind, pdfs, macro, *sim.flag_field,
                core::span<const core::Index>(vec.data(), vec.size()),
                zd, ctx.Nx, ctx.Ny, ctx.Nz);
            if (bc)
                sim.pdf_scheme->add_boundary_sweep(
                    std::make_shared<pipeline::BoundarySweep>(std::move(bc)));
            });
        }
    }

#ifdef OPENCAL_ENABLE_CUDA
    // Register GPU boundary sweeps to Scheduler Phase B1
    int gpu_boundary_total = 0;
    for (auto& gbs : ctx.gpu_boundary_sweeps) {
        if (gbs && gbs->count() > 0) {
            sim.pdf_scheme->add_boundary_sweep(gbs, "gpu_boundary");
            gpu_boundary_total += static_cast<int>(gbs->count());
        }
    }
    OPENCAL_TRACE("GPU boundaries registered: sweeps=", ctx.gpu_boundary_sweeps.size(),
                  " total_boundary_ops=", gpu_boundary_total);
#endif
}

// ═══ 11. Observers ═══

static void compile_observers(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;
    auto& idx_lists = *sim.index_lists;

    for (const auto &obs_spec : s.execution.observers)
    {
        auto& cfg = obs_spec.config;
        core::Index interval = static_cast<core::Index>(
            core::get_val_or<int64_t>(cfg, "interval", int64_t(100)));
        std::string out_path = core::get_val_or<std::string>(cfg, "output_path", obs_spec.type + ".csv");

        std::shared_ptr<core::IObserver> obs;
        {
            using ObserverRegistry =
                core::Registry<std::string,
                               std::unique_ptr<core::IObserver>>;
            auto uniq = ObserverRegistry::instance().try_create(
                obs_spec.type);
            if (uniq) {
                pipeline::ObserverFactoryArgs fargs{
                    cfg, interval, out_path,
                    sim, s, *ctx.prep, idx_lists,
                    *sim.driver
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
                cfg, interval, out_path,
                sim, s, *ctx.prep, idx_lists,
                *sim.driver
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
            using ConfiguredObserverRegistry = core::Registry<
                std::string, std::unique_ptr<core::IObserver>,
                const core::ObserverConfig&>;
            obs = ConfiguredObserverRegistry::instance().try_create(
                obs_spec.type, c);
        }

        if (obs) {
            OPENCAL_DEBUG("Observer '", obs_spec.type, "' registered at interval=", interval);
            sim.driver->add_observer(std::move(obs), interval);
        } else {
            OPENCAL_WARN("Observer type '", obs_spec.type,
                         "' not found in core::Registry — observer will NOT run. "
                         "Check that the observer is registered before compile().");
        }
    }
}

// ═══ 12. Convergence ═══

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
        sim.driver->add_observer(std::move(obs), interval);
    }
}

// ═══ 13. MPI Halo exchange ═══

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

        ctx.sim.pdf_scheme->set_halo_exchange(
            [halo_xchg](int p) { halo_xchg->begin(p); },
            [halo_xchg]()      { halo_xchg->end(); });
        OPENCAL_INFO_ALL("MPI: halo exchange registered");
    }
#endif
}

// ═══ 14. Diagnostic dashboard ═══

static void compile_diagnostics(const CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;

    OPENCAL_INFO("── Diagnostic Dashboard ──");
    OPENCAL_INFO("  Grid: ", static_cast<long long>(ctx.Nx), " × ",
                 static_cast<long long>(ctx.Ny), " × ",
                 static_cast<long long>(ctx.Nz),
                 "  nodes=", static_cast<long long>(ctx.num_nodes));
    OPENCAL_INFO("  Distributions: ", static_cast<int>(sim.distributions.size()));
    for (const auto &d : sim.distributions)
    {
        OPENCAL_INFO("    [", d.name, "] ", lattice_name(d.lattice_tag),
                     " macro=", d.has_macro_fields, " force=", d.has_force_field,
                     " tau=", d.tau, " omega=", d.omega());
    }
    OPENCAL_INFO("  Dx = ", s.grid.dx[0]);
    if (!sim.distributions.empty()) {
        auto& d = sim.distributions[0];
        OPENCAL_INFO("  tau = ", d.tau, "  omega = ", d.omega());
    }
    OPENCAL_INFO("──────────────────────────────");
}

} // anonymous namespace

// ============================================================================
//  run() 
// ============================================================================

namespace {

// Representation-neutral access to the committed macroscopic field.  A PDF
// block has a dedicated macro strip; a moment block keeps rho/u in its own
// storage, so the view is built around the current layer here and lives only
// for the duration of the callback.
static bool invoke_step_callback(SimulationAssembly& sim,
                                 const SimulationSpec& s, core::Index step,
                                 observers::ObserverOutput& obs_out)
{
    if (sim.distributions.empty() || !s.step_callback)
        return false;

    auto& d = sim.distributions[0];
    if (d.representation == core::RepresentationKind::Moment)
    {
        const core::Index nx = s.grid.Nx;
        const core::Index ny = s.grid.Ny;
        const core::Index nz = s.grid.Nz == 0 ? 1 : s.grid.Nz;
        switch (d.lattice_tag)
        {
        case LatticeTag::D2Q9: {
            auto& state = d.moment_state<2>();
            auto view = opencal::representation::moment::MomentView<2>(
                state.storage().current(), state.storage().macro_params(),
                state.storage().pi_params());
            domain::MacroFieldView macro(domain::AnyFieldView(view), nx, ny, nz);
            s.step_callback(step, macro, obs_out);
            return true;
        }
        case LatticeTag::D3Q19:
        case LatticeTag::D3Q27: {
            auto& state = d.moment_state<3>();
            auto view = opencal::representation::moment::MomentView<3>(
                state.storage().current(), state.storage().macro_params(),
                state.storage().pi_params());
            domain::MacroFieldView macro(domain::AnyFieldView(view), nx, ny, nz);
            s.step_callback(step, macro, obs_out);
            return true;
        }
        default:
            return false;
        }
    }

    auto macro = d.macro_field();
    if (!macro)
        return false;
    s.step_callback(step, *macro, obs_out);
    return true;
}

} // namespace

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

        // Publish the committed initial state so interval observers record
        // step 0 exactly once.  The driver mirrors the scheme's counter.
        if (sim.scheme)
            sim.driver->observe_initial(sim.scheme->step_index(),
                                        sim.scheme->current_parity());

        OPENCAL_INFO("Starting main loop: ", static_cast<long long>(max_steps),
                     " steps, log every ", static_cast<long long>(log_interval));
        pipeline::run_steps(max_steps, [&]() {
            sim.driver->execute_step(*sim.scheme);

            // Convergence / divergence decisions are globally consistent:
            // both StatisticsConvergenceMonitor and ConvergenceMonitor
            // compute their metrics via MPI_Allreduce (global_sum /
            // global_max / global_lor), so has_converged() and
            // has_diverged() return the same value on every rank.
            // No rank can exit the loop while others continue → no
            // deadlock in subsequent halo exchanges.

            if (sim.diverged())
            {
                OPENCAL_ERROR("DIVERGED at step ", static_cast<long long>(step));
                sim.timer.report(sim.index_lists ? sim.index_lists->fluid().size() : s.grid.num_nodes(), step);
                return false;
            }
            if (sim.has_converged())
            {
                if (sim.stats_conv_monitor_)
                    OPENCAL_INFO("Converged at step ", static_cast<long long>(step),
                                 ", σ/E: ", sim.stats_relative_std());
                else
                    OPENCAL_INFO("Converged at step ", static_cast<long long>(step),
                                 ", residual: ", sim.residual());
                return false;
            }
            if (step % log_interval == 0)
            {
                invoke_step_callback(sim, s, step, obs_out);
                if (!sim.distributions.empty() && sim.distributions[0].macro_view)
                    obs_out.write_vti_snapshot("field", sim, step);
            }
            ++step;
            return true;
        });

        // Write manifest at end of simulation
        if (!sim.distributions.empty() && sim.distributions[0].macro_view)
        {
            auto &mv = *sim.distributions[0].macro_view;
            obs_out.write_manifest(mv.nx(), mv.ny(), mv.nz());
        }

        sim.timer.report(sim.index_lists ? sim.index_lists->fluid().size() : s.grid.num_nodes(), step);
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
                    if (!ov) continue;
                    ComponentSpec cs;
                    cs.type = core::get_val_or<std::string>(ov.value(), "type", std::string{});
                    if (cs.type.empty()) continue;
                    cs.config = ov.value();  // cfg::View sub-object — observer reads its own params
                    e.observers.push_back(std::move(cs));
                }
            }
        }
        return e;
    }

namespace pipeline {

SchemeBuildResult build_pdf_scheme(SchemeBuildContext& ctx)
{
    auto* state = static_cast<CompileContext*>(ctx.representation_state);
    ASSERT_ENSURE(state != nullptr, InvalidArgument, "SchemeBuildContext",
                  "PDF builder requires the in-flight compile context");
    return assemble_pdf_scheme(*state);
}

} // namespace pipeline

} // namespace opencal
