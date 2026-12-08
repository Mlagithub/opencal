#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/pipeline/pdf_scheme_access.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/field_snapshot_observer.hpp>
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
#include <OpenCAL/decomposition/greedy_balancer.hpp>
#include <OpenCAL/decomposition/load_balancer.hpp>
#include <OpenCAL/boundaries/boundary_condition_registry.hpp>
#include <OpenCAL/pipeline/case_setup.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/observer_factory_args.hpp>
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

#include "compile_context.hpp"

namespace opencal
{

    namespace
    {

        // Helper for std::visit pattern matching
        template <class... Ts>
        struct overloaded : Ts...
        {
            using Ts::operator()...;
        };
        template <class... Ts>
        overloaded(Ts...) -> overloaded<Ts...>;

        // Forward declarations
        static void compile_preprocessing(CompileContext &ctx);
        static void compile_materials(CompileContext &ctx);
        static void compile_mpi_decomposition(CompileContext &ctx);
        static void compile_mpi_local_data(CompileContext &ctx);
        static void compile_assembly_base(CompileContext &ctx);
        static void compile_common_storage(CompileContext &ctx);

    } // anonymous namespace

    // ============================================================================
    //  add_zones_to_pipeline
    // ============================================================================

    /// Map a YAML boundary_kind string to the corresponding NodeFlag.
    /// Returns NodeFlag::FLUID for unknown keys.
    inline core::NodeFlag map_boundary_kind_to_flag(const std::string &bk)
    {
        if (bk == "BounceBack")
            return core::NodeFlag::SOLID_BOUNCE_BACK;
        if (bk == "CurvedWall")
            return core::NodeFlag::SOLID_CURVED;
        if (bk == "MovingWall")
            return core::NodeFlag::MOVING_WALL;
        if (bk == "VelocityInlet")
            return core::NodeFlag::INLET_VELOCITY;
        if (bk == "PressureInlet")
            return core::NodeFlag::INLET_PRESSURE;
        if (bk == "ZeroGradientOutlet" ||
            bk == "ConvectiveOutlet" ||
            bk == "ConvectiveOutflow")
            return core::NodeFlag::OUTLET;
        if (bk == "Symmetry")
            return core::NodeFlag::SYMMETRY;
        if (bk == "Periodic")
            return core::NodeFlag::PERIODIC;
        return core::NodeFlag::FLUID;
    }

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
            core::NodeFlag flag = map_boundary_kind_to_flag(bk);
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
        if (representation_name == "Moment")
        {
            representation = core::RepresentationKind::Moment;
        }
        else
        {
            ASSERT_ENSURE(representation_name == "Pdf", ConfigValidationFailed,
                          "Physics.Representation",
                          "Unknown representation: " + representation_name);
        }

        pipeline::SchemeKind scheme = pipeline::SchemeKind::Pull;
        try
        {
            scheme = pipeline::scheme_kind_from_string(scheme_name);
        }
        catch (const std::invalid_argument &error)
        {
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

        apply_case_setup(sim.spec_, root_view);

        // 7. Keep model alive
        sim.model_ = std::move(model);
        return sim;
    }

    // ============================================================================
    //  Simulation::compile() — orchestrates the compilation pipeline
    // ============================================================================

    void Simulation::compile()
    {
        // The assembly lives in the Simulation object so its address is stable
        // for the whole run: MpiHaloExchange and API observers store &sim.
        assembly_.emplace();
        auto &sim = *assembly_;

        CompileContext ctx{
            .spec = spec_,
            .model = *model_,
            .root_view = root_view_,
            .material_ids = _material_ids_,
            .material_table = _material_table_,
            .sim = sim};

        // Grid, zones and node classification are shared by every
        // representation, so preprocessing always runs first.
        compile_preprocessing(ctx);
        compile_materials(ctx);

        // Backend/representation matrix is validated once, before any storage
        // or decomposition work happens.
        if (spec_.execution.backend == Backend::Cuda &&
            spec_.representation != core::RepresentationKind::Pdf)
        {
            ASSERT_ENSURE(false, ConfigValidationFailed, "Execution.Backend",
                          "CUDA is only available for the PDF representation");
        }
#ifdef OPENCAL_ENABLE_MPI
        if (spec_.representation != core::RepresentationKind::Pdf &&
            communication::MpiGuard::instance().enabled())
        {
            ASSERT_ENSURE(false, ConfigValidationFailed, "Representation",
                          "the moment representation does not support MPI yet");
        }
#endif

        // Spatial decomposition is a PDF-only capability today; moment runs
        // on the global grid.  Storage allocation is shared by both.
        if (spec_.representation == core::RepresentationKind::Pdf)
            compile_mpi_decomposition(ctx);
        compile_common_storage(ctx);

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

        // Infrastructure observers are part of the compiled pipeline, not the
        // user-facing spec: the field snapshot follows LogInterval.
        const core::Index log_interval =
            static_cast<core::Index>(spec_.execution.log_interval);
        if (log_interval > 0)
        {
            static const domain::IndexLists kEmptyIndexLists;
            const domain::IndexLists &index_lists =
                sim.index_lists ? *sim.index_lists : kEmptyIndexLists;
            auto observer =
                std::make_shared<observers::FieldSnapshotObserver>(
                    log_interval, output_dir_);
            pipeline::ObserverFactoryArgs fargs{
                cfg::View{nullptr}, core::Index{0}, output_dir_,
                sim, spec_, *ctx.prep, index_lists, *sim.driver};
            observer->configure(fargs);
            sim.driver->add_observer(observer);
        }

        OPENCAL_INFO("Compilation complete: '", spec_.name, "'");
    }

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

            // Give both representations a valid flag field.  The PDF classifier
            // replaces it with the inner/outer classification later; moment keeps
            // this local view so generic observers can inspect the domain.
            sim.flag_field =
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

            sim.nx = ctx.Nx;
            sim.ny = ctx.Ny;
            sim.nz = ctx.Nz == 0 ? 1 : ctx.Nz;
            sim.per_x = eff_per_x;
            sim.per_y = eff_per_y;
            sim.per_z = eff_per_z;

            OPENCAL_INFO("Allocating model state...");
            const ModelDefinition definition = ctx.model.definition();
            ctx.model_blocks = pipeline::StateFactory::create(sim, definition);

            initialization::InitialFieldSet fields;
            fields.reset(sim.nx * sim.ny * sim.nz, /*write_all=*/1);
            ctx.model.initialize_default_state(s, fields);
            initialization::project_initial_fields(sim, fields, definition);

            ctx.model.initialize_fields(sim, ctx.model_blocks, s,
                                        ctx.prep->zones, /*sdf*/ nullptr);
            OPENCAL_INFO("Storage allocated: ", sim.distributions.size(),
                         " distribution(s).");

            if (s.representation == core::RepresentationKind::Pdf)
                initialization::apply_initial_conditions(sim, s, *ctx.prep,
                                                         ctx.physical_flag_field,
                                                         definition);
        }

        /// Distribution (PDF) lowering: the phase sequence the PDF representation
        /// needs.  Registered as the Pdf/Pull scheme builder so compile() never
        /// branches on the representation.
    } // anonymous namespace
    namespace
    {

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
            if (auto zv = ctx.root_view->subobj("Zones"))
                add_zones_to_pipeline(pp, *zv);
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

                    if (ctx.root_view)
                    {
                        // Read Blocks array
                        if (auto dv = ctx.root_view->lookup("Domain.Decomposition.Blocks"))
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
                        local_flag_field.set_flag(local_idx, core::NodeFlag::SOLID_BOUNCE_BACK);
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

        // ═══ 7. GridClassifier — unified point classification + inner/outer ═══

        static void compile_assembly_base(CompileContext &ctx)
        {
            ctx.sim.material_ids = std::move(ctx.material_ids);
            ctx.sim.material_table = std::move(ctx.material_table);
            OPENCAL_INFO("Assembly base created.");
        }

        // ═══ 6. Storage allocation + PDF init ═══

    } // anonymous namespace

    void Simulation::initialize()
    {
        if (assembly_)
            return;

        namespace fs = std::filesystem;
        fs::create_directories(output_dir_);
        init_lbm_logger(output_dir_ + "/" + spec_.name + ".log");
        OPENCAL_INFO("=== Case: ", spec_.name, " ===");

        try
        {
            compile();
        }
        catch (...)
        {
            assembly_.reset();
            throw;
        }

        auto &sim = *assembly_;

        // Termination predicates are owned by the assembly; the driver
        // sequences them after every step attempt.
        //
        // Both metrics are globally consistent: StatisticsConvergenceMonitor
        // and ConvergenceMonitor compute through MPI_Allreduce (global_sum /
        // global_max / global_lor), so has_converged() and has_diverged()
        // return the same value on every rank.  No rank exits while others
        // continue, so subsequent halo exchanges cannot deadlock.
        sim.driver->set_stop_conditions(
            [this] { return assembly_->has_converged(); },
            [this] { return assembly_->diverged(); });

        // Publish the committed initial state so interval observers record
        // step 0 exactly once.  The driver mirrors the scheme's counter.
        if (sim.scheme)
            sim.driver->observe_initial(sim.scheme->step_index(),
                                        sim.scheme->current_parity());
    }

    bool Simulation::step()
    {
        if (!assembly_ || !assembly_->scheme)
            return false;

        auto &sim = *assembly_;
        const pipeline::StepOutcome outcome =
            sim.driver->execute_step(*sim.scheme);

        if (outcome.reason == pipeline::StopReason::Diverged)
        {
            OPENCAL_ERROR("DIVERGED at step ", static_cast<long long>(step_));
            sim.timer.report(
                sim.index_lists ? sim.index_lists->fluid().size()
                                : spec_.grid.num_nodes(),
                step_);
            return false;
        }
        if (outcome.reason == pipeline::StopReason::Converged)
        {
            if (sim.stats_conv_monitor_)
                OPENCAL_INFO("Converged at step ", static_cast<long long>(step_),
                             ", σ/E: ", sim.stats_relative_std());
            else
                OPENCAL_INFO("Converged at step ", static_cast<long long>(step_),
                             ", residual: ", sim.residual());
            return false;
        }

        ++step_;
        return true;
    }

    bool Simulation::run_to(core::Index target_step)
    {
        initialize();
        while (step_ < target_step)
        {
            if (!step())
                return false;
        }
        return true;
    }

    void Simulation::run()
    {
        initialize();

        auto &sim = *assembly_;
        const core::Index max_steps =
            static_cast<core::Index>(spec_.execution.max_steps);
        const core::Index log_interval =
            static_cast<core::Index>(spec_.execution.log_interval);

        OPENCAL_INFO("Starting main loop: ", static_cast<long long>(max_steps),
                     " steps, log every ", static_cast<long long>(log_interval));
        run_to(max_steps);

        // Write manifest at end of simulation
        if (!sim.distributions.empty() && sim.distributions[0].macro_view)
        {
            observers::ObserverOutput obs_out(output_dir_);
            obs_out.register_vti("field");
            auto &mv = *sim.distributions[0].macro_view;
            obs_out.write_manifest(mv.nx(), mv.ny(), mv.nz());
        }

        sim.timer.report(
            sim.index_lists ? sim.index_lists->fluid().size()
                            : spec_.grid.num_nodes(),
            step_);
        OPENCAL_INFO("Simulation '", spec_.name, "' finished at step ",
                     static_cast<long long>(step_));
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
                    ObserverSpec cs;
                    cs.type = core::get_val_or<std::string>(ov.value(), "type", std::string{});
                    if (cs.type.empty())
                        continue;
                    cs.config = ov.value(); // cfg::View sub-object — observer reads its own params
                    e.observers.push_back(std::move(cs));
                }
            }
        }
        return e;
    }

} // namespace opencal
