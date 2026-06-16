#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/performance_observer.hpp>
#include <OpenCAL/pipeline/convergence_monitor.hpp>
#include <OpenCAL/pipeline/statistics_convergence_monitor.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>
#include <OpenCAL/dynamics/sgs/sgs_decorator.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky.hpp>
#include <OpenCAL/dynamics/sgs/wale.hpp>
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
#include <OpenCAL/decomposition/load_balancer.hpp>
#include <OpenCAL/pipeline/local_domain.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/backend/gpu_sweep.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/backend/gpu_sweep_boundary.hpp>
#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/backend/gpu_compiler.hpp>
// NOTE: GPU boundary registration headers (gpu_bounce_back.hpp etc.)
// contain <<<...>>> kernel launch syntax and are ONLY compiled by nvcc
// via src/backend/gpu_boundary_register.cu.  Do NOT include them here.
#include <OpenCAL/communication/distributed_topology.hpp>
#include <OpenCAL/communication/halo_exchange.hpp>
#endif

#include <filesystem>
#include <cmath>

namespace opencal
{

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

            core::Vector<float, 3> vel = core::get_vec_or<float, 3>(zv.value(), "velocity");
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
                    core::get_vec_or<float, 3>(geom.value(), "min"),
                    core::get_vec_or<float, 3>(geom.value(), "max"));
            }
            else if (*gt == "Plane")
            {
                if (!geom->lookup("origin") || !geom->lookup("normal"))
                    continue;
                ind = std::make_shared<preprocessing::PlaneIndicator>(
                    core::get_vec_or<float, 3>(geom.value(), "origin"),
                    core::get_vec_or<float, 3>(geom.value(), "normal"));
            }
            else if (*gt == "Cylinder")
            {
                auto c = core::get_vec_or<float, 3>(geom.value(), "center");
                float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
                int ax = 2;
                std::string s_ax = core::get_val_or<std::string>(geom.value(), "axis", "z");
                if (s_ax == "x")
                    ax = 0;
                else if (s_ax == "y")
                    ax = 1;
                float h = core::get_val_or<float>(geom.value(), "height", 0.0f);
                ind = std::make_shared<preprocessing::CylinderIndicator>(c, r, ax, h);
            }
            else if (*gt == "Sphere")
            {
                auto c = core::get_vec_or<float, 3>(geom.value(), "center");
                float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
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
                    core::Vector<float, 3> vmin{1e30f, 1e30f, 1e30f};
                    core::Vector<float, 3> vmax{-1e30f, -1e30f, -1e30f};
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
                            auto lo = core::get_vec_or<float, 3>(geom.value(), "min");
                            auto hi = core::get_vec_or<float, 3>(geom.value(), "max");
                            for (int j = 0; j < 3; ++j)
                            {
                                vmin[j] = std::min(vmin[j], lo[j]);
                                vmax[j] = std::max(vmax[j], hi[j]);
                            }
                        }
                        else if (*gt == "Cylinder")
                        {
                            auto c = core::get_vec_or<float, 3>(geom.value(), "center");
                            float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
                            float h = core::get_val_or<float>(geom.value(), "height", 0.0f);
                            std::string s_ax = core::get_val_or<std::string>(geom.value(), "axis", "z");
                            float hh = h * 0.5f;
                            core::Vector<float, 3> ext{r, r, r};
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
                            auto c = core::get_vec_or<float, 3>(geom.value(), "center");
                            float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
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

    SimulationAssembly Simulation::compile()
    {
        auto &s = spec_;
        core::Index Nx = s.grid.Nx, Ny = s.grid.Ny, Nz = s.grid.Nz;
        core::Index num_nodes = s.grid.num_nodes();
        OPENCAL_INFO("Compiling '", s.name, "': ",
                     static_cast<long long>(Nx), "x",
                     static_cast<long long>(Ny), "x",
                     static_cast<long long>(Nz));

        // ── Preprocessing ──────────────────────────────────────────────────
        preprocessing::PreprocessingPipeline pp;
        pp.set_domain(Nx, Ny, Nz, s.grid.domain_min, s.grid.dx);
        if (auto zv = root_view_->subobj("Zones"))
            add_zones_to_pipeline(pp, *zv);
        auto prep = pp.execute();
        OPENCAL_INFO("Preprocessing: fluid=",
                     static_cast<long long>(prep.index_lists.fluid().size()),
                     " solid=",
                     static_cast<long long>(prep.index_lists.solid_bounce_back().size()));

        // ── Material system ────────────────────────────────────────────────
        {
            MaterialTable mat_table;
            std::unordered_map<std::string, int> name_to_id;
            mat_table.push_back(Material{"default"});
            name_to_id[""] = 0;

            if (auto mat_section = root_view_->subobj("Materials"))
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

            for (const auto &zd : prep.zones)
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

            auto mat_ids = prep.material_ids;
            for (auto &mid : mat_ids)
            {
                if (mid >= 0 && static_cast<size_t>(mid) < prep.zones.size())
                {
                    const auto &zd = prep.zones[mid];
                    std::string mat_key = zd.material_name.empty() ? zd.name : zd.material_name;
                    auto it = name_to_id.find(mat_key);
                    mid = static_cast<int16_t>(it != name_to_id.end() ? it->second : 0);
                }
                else
                {
                    mid = 0;
                }
            }
            _material_ids_ = std::move(mat_ids);
            _material_table_ = std::move(mat_table);
        }

        // ═══ MPI: Domain decomposition ═══
        // After preprocessing we know the global grid and flag field.
        // If MPI is available and more than one rank, decompose the domain
        // into blocks and keep only this rank's local block.
        core::Index global_Nx = Nx, global_Ny = Ny, global_Nz = Nz;
        bool use_mpi = false;
        communication::MpiBlockInfo my_block_info;
        pipeline::LocalDomain local_domain;
        std::vector<communication::MpiBlockInfo> all_mpi_blocks;
#ifdef OPENCAL_ENABLE_MPI
        {
            auto& mpi = communication::MpiGuard::instance();
            if (mpi.enabled()) {
                use_mpi = true;

                // ── Read decomposition spec from YAML ────────────────────
                domain::BlockDecompositionSpec bspec;
                bspec.blocks = {mpi.size(), 1, 1};  // default: 1D along X
                bspec.halo_radius = 1;
                std::string assign_mode_str = "Greedy";
                std::string pack_mode_str  = "FullPdf";

                if (root_view_) {
                    // Read Blocks array
                    if (auto dv = root_view_->lookup("Domain.Decomposition.Blocks")) {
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
                    if (auto dv = root_view_->lookup("Domain.Decomposition.HaloRadius"))
                        bspec.halo_radius = core::get_val_or<int64_t>(dv.value(), int64_t(1));
                    assign_mode_str = core::get_val_or<std::string>(*root_view_,
                        "Domain.Decomposition.AssignMode", std::string("Greedy"));
                    pack_mode_str = core::get_val_or<std::string>(*root_view_,
                        "Execution.Communication.PdfMode", std::string("FullPdf"));
                }

                // 1. Generate blocks
                auto forest = domain::DomainDecomposer::generate_uniform(
                    Nx, Ny, Nz, bspec);

                // 2. Create load balancer from config via ComponentFactory.
                //    Defensive: check known names first — create() throws
                //    (ASSERT_ENSURE) on unknown names.  Fall back to Greedy.
                auto balancer = core::ComponentFactory<decomposition::ILoadBalancer>::instance().create(assign_mode_str);
                if (!balancer) {
                    OPENCAL_WARN("Unsupported AssignMode '", assign_mode_str,
                                 "'.  Falling back to GreedyBalancer.");
                    balancer = std::make_unique<decomposition::GreedyBalancer>();
                }

                auto rank_to_blocks = balancer->assign(forest, mpi.size(),
                    use_mpi ? &prep.flag_field : nullptr);

                // 3. Build communication metadata.
                    // Determine the lattice Q from the model so that we only
                    // iterate actual velocity directions (D3Q19=19, D2Q9=9,
                    // D3Q27=27).  Default to 27 when the model hasn't declared
                    // distributions yet (shouldn't happen at this point).
                    int lattice_q = 27;
                    {
                        auto dist_specs = model_->distribution_specs();
                        if (!dist_specs.empty()) {
                            lattice_q = ::opencal::lattice_q(dist_specs[0].lattice);
                        }
                    }
                    auto all_infos = communication::HaloTopologyBuilder::build(
                        forest, rank_to_blocks, lattice_q);
                all_mpi_blocks = all_infos;

                // 4. Collect my blocks + build LocalDomain
                for (auto& info : all_infos) {
                    if (info.owner_rank == mpi.rank())
                        local_domain.blocks.push_back(info);
                }
                local_domain.owner_rank = mpi.rank();

                if (local_domain.blocks.empty()) {
                    OPENCAL_ERROR("MPI: rank ", mpi.rank(),
                                  " has no blocks assigned");
                } else {
                    // Use the first (and typically only) block for grid sizing
                    my_block_info = local_domain.blocks[0];

                    // 5. Use local block dimensions for subsequent allocation.
                    //    Keep global_Nx/y/z for coordinate mapping;
                    //    Nx/y/z now become the LOCAL grid dimensions.
                    core::Index local_Nx = my_block_info.local_Nx;
                    core::Index local_Ny = my_block_info.local_Ny;
                    core::Index local_Nz = my_block_info.local_Nz;
                    Nx = local_Nx;
                    Ny = local_Ny;
                    Nz = local_Nz;
                    num_nodes = local_Nx * local_Ny * local_Nz;
                    s.grid.Nx = local_Nx;
                    s.grid.Ny = local_Ny;
                    s.grid.Nz = local_Nz;

                    OPENCAL_INFO("MPI: rank ", mpi.rank(), "/", mpi.size(),
                                 " — block ", static_cast<long long>(my_block_info.block_id),
                                 " local grid ", static_cast<long long>(local_Nx),
                                 "×", static_cast<long long>(local_Ny),
                                 "×", static_cast<long long>(local_Nz),
                                 " (global: ",
                                 static_cast<long long>(global_Nx),
                                 "×", static_cast<long long>(global_Ny),
                                 "×", static_cast<long long>(global_Nz), ")");
                    OPENCAL_INFO("MPI: cross-rank halos: ",
                                 my_block_info.communication_halos.size(),
                                 " directions  (assign=", assign_mode_str,
                                 ", pack=", pack_mode_str, ")");
                }
            }
        }
#endif // OPENCAL_ENABLE_MPI

        // ═══ MPI: Extract local FlagField from global ═══
        // Inner cells are mapped to their global indices.  Ghost cells at
        // MPI decomposition boundaries are FLUID (filled by halo exchange).
        // Ghost cells at physical domain boundaries are tagged by checking
        // whether their would-be global index falls within the global domain.
        domain::FlagField local_flag_field(num_nodes);
        if (use_mpi) {
            const int hx = my_block_info.halo_x;
            const int hy = my_block_info.halo_y;
            const int hz = my_block_info.halo_z;
            // Nx/Ny/Nz are now the local block dimensions (set above)
            const core::Index inner_Nx = Nx - 2 * hx;
            const core::Index inner_Ny = Ny - 2 * hy;
            const core::Index inner_Nz = Nz - 2 * hz;

            for (core::Index iz = 0; iz < Nz; ++iz) {
                int iz_rel = static_cast<int>(iz) - hz;
                bool z_ghost = (iz_rel < 0) || (iz_rel >= static_cast<int>(inner_Nz));

                for (core::Index iy = 0; iy < Ny; ++iy) {
                    int iy_rel = static_cast<int>(iy) - hy;
                    bool y_ghost = (iy_rel < 0) || (iy_rel >= static_cast<int>(inner_Ny));

                    for (core::Index ix = 0; ix < Nx; ++ix) {
                        core::Index local_idx = iz * Ny * Nx + iy * Nx + ix;
                        int ix_rel = static_cast<int>(ix) - hx;
                        bool x_ghost = (ix_rel < 0) || (ix_rel >= static_cast<int>(inner_Nx));

                        if (x_ghost || y_ghost || z_ghost) {
                            // Ghost cell: check global position to distinguish
                            // MPI boundary from domain boundary.
                            int gx = static_cast<int>(my_block_info.global_offset_x) + ix_rel;
                            int gy = static_cast<int>(my_block_info.global_offset_y) + iy_rel;
                            int gz = static_cast<int>(my_block_info.global_offset_z) + iz_rel;

                            bool in_global = (gx >= 0 && gx < static_cast<int>(global_Nx))
                                          && (gy >= 0 && gy < static_cast<int>(global_Ny))
                                          && (gz >= 0 && gz < static_cast<int>(global_Nz));
                            if (in_global) {
                                // MPI boundary ghost — MUST inherit the true global flag to preserve 
                                // physical boundaries (e.g. bounce-back) that lie on the MPI interface.
                                core::Index global_idx = gz * global_Ny * global_Nx + gy * global_Nx + gx;
                                local_flag_field.set_flag(local_idx, prep.flag_field.get_flag(global_idx));
                            } else {
                                // Physical domain boundary — mark as wall
                                local_flag_field.set_flag(local_idx,
                                    core::NodeFlag::SOLID_BOUNCE_BACK);
                            }
                        } else {
                            // Inner cell — map to global index
                            core::Index global_idx =
                                static_cast<core::Index>(ix_rel + static_cast<int>(my_block_info.global_offset_x))
                              + static_cast<core::Index>(iy_rel + static_cast<int>(my_block_info.global_offset_y)) * global_Nx
                              + static_cast<core::Index>(iz_rel + static_cast<int>(my_block_info.global_offset_z)) * global_Ny * global_Nx;
                            local_flag_field.set_flag(local_idx,
                                prep.flag_field.get_flag(global_idx));
                        }
                    }
                }
            }
        } else {
            local_flag_field = prep.flag_field;
        }

        // ═══ MPI: Rebuild IndexLists for local grid ═══
        // Ghost cells at MPI boundaries are passive data containers — they
        // receive halo data but must NOT participate in collision sweeps
        // or convergence monitoring.  We skip them when building the FLUID
        // list and instead only add them as a marker for the inner/outer
        // reclassification pass below.
        domain::IndexLists local_idx_lists;
        std::vector<core::Index> mpi_ghost_cells;  // track for Fix 2
        if (use_mpi) {
            const int hx = my_block_info.halo_x;
            const int hy = my_block_info.halo_y;
            const int hz = my_block_info.halo_z;
            const core::Index inner_Nx = Nx - 2 * hx;
            const core::Index inner_Ny = Ny - 2 * hy;
            const core::Index inner_Nz = Nz - 2 * hz;

            // Helper: is this local index an MPI ghost (not domain boundary)?
            auto is_mpi_ghost = [&](core::Index ix, core::Index iy, core::Index iz) -> bool {
                int ix_rel = static_cast<int>(ix) - hx;
                int iy_rel = static_cast<int>(iy) - hy;
                int iz_rel = static_cast<int>(iz) - hz;
                if ((ix_rel >= 0 && ix_rel < static_cast<int>(inner_Nx)) &&
                    (iy_rel >= 0 && iy_rel < static_cast<int>(inner_Ny)) &&
                    (iz_rel >= 0 && iz_rel < static_cast<int>(inner_Nz)))
                    return false;  // inner cell
                int gx = static_cast<int>(my_block_info.global_offset_x) + ix_rel;
                int gy = static_cast<int>(my_block_info.global_offset_y) + iy_rel;
                int gz = static_cast<int>(my_block_info.global_offset_z) + iz_rel;
                return (gx >= 0 && gx < static_cast<int>(global_Nx) &&
                        gy >= 0 && gy < static_cast<int>(global_Ny) &&
                        gz >= 0 && gz < static_cast<int>(global_Nz));
            };

            for (core::Index idx = 0; idx < num_nodes; ++idx) {
                // Compute local coordinates
                core::Index iz = idx / (Ny * Nx);
                core::Index iy = (idx / Nx) % Ny;
                core::Index ix = idx % Nx;

                if (is_mpi_ghost(ix, iy, iz)) {
                    // MPI ghost — track for reclassification but do NOT
                    // add to normal IndexLists (not a real fluid cell)
                    mpi_ghost_cells.push_back(idx);
                } else {
                    core::NodeFlag flag = local_flag_field.get_flag(idx);
                    local_idx_lists.add_node(idx, flag);
                }
            }
        } else {
            local_idx_lists = prep.index_lists;
        }

        // ── Build assembly ─────────────────────────────────────────────────
        SimulationAssembly sim;
        sim.use_mpi = use_mpi;
        sim.global_Nx = global_Nx;
        sim.global_Ny = global_Ny;
        sim.global_Nz = global_Nz;
        sim.mpi_blocks = std::move(all_mpi_blocks);
        sim.flag_field = std::make_shared<domain::FlagField>(local_flag_field);
        sim.index_lists = std::make_shared<domain::IndexLists>(local_idx_lists);
        sim.scheduler = std::make_unique<pipeline::Scheduler>();
        sim.scheduler->set_stability_check_interval(
            static_cast<core::Index>(s.execution.stability_check_interval));
        sim.scheduler->set_mpi_enabled(use_mpi);
        sim.material_ids = std::move(_material_ids_);
        sim.material_table = std::move(_material_table_);
        OPENCAL_INFO("Assembly base created.");

        auto &idx_lists = *sim.index_lists;

        // ═══ 1. Allocate storage from model declarations ═══
        auto dist_specs = model_->distribution_specs();
        for (auto &ds : dist_specs)
        {
            auto &d = sim.distributions.emplace_back();
            d.name = ds.name;
            d.lattice_tag = ds.lattice;
            d.has_macro_fields = ds.has_macro_fields;
            d.has_force_field = ds.has_force_field;
            d.tau = static_cast<core::real_t>(ds.tau);
            d.rho_init = static_cast<core::real_t>(ds.rho_init);

            d.pdf_storage = std::make_shared<domain::FieldStorage>(num_nodes, 2 * d.q());
            d.pdf_view_any = core::LatticeFactory::create_pdf_view(
                ds.lattice, *d.pdf_storage,
                s.grid.Nx, s.grid.Ny, s.grid.Nz,
                s.grid.per_x, s.grid.per_y, s.grid.per_z);

            if (ds.has_macro_fields)
            {
                d.macro_storage = std::make_shared<domain::FieldStorage>(num_nodes, 4);
                d.macro_view.emplace(*d.macro_storage,
                                     s.grid.Nx, s.grid.Ny, s.grid.Nz,
                                     s.grid.per_x, s.grid.per_y, s.grid.per_z);
            }
            if (ds.has_force_field)
            {
                d.force_storage = std::make_shared<domain::FieldStorage>(num_nodes, 3);
                d.force_view.emplace(*d.force_storage,
                                     s.grid.Nx, s.grid.Ny, s.grid.Nz,
                                     s.grid.per_x, s.grid.per_y, s.grid.per_z);
                sim.scheduler->add_force_field(*d.force_view);
            }
            for (auto &sf : ds.scalar_fields)
            {
                auto st = std::make_shared<domain::FieldStorage>(num_nodes, 1);
                d.scalar_views.emplace(sf, domain::ScalarView(
                                               *st, s.grid.Nx, s.grid.Ny, s.grid.Nz,
                                               s.grid.per_x, s.grid.per_y, s.grid.per_z));
                d.scalar_storages.push_back(std::move(st)); // keep FieldStorage alive
            }
        }

        OPENCAL_INFO("Storage allocated: ", sim.distributions.size(), " distribution(s).");

        // ═══ 2. Model initialises PDF fields ═══
        OPENCAL_INFO("Initializing PDF fields...");
        model_->init_fields(sim, s, prep.zones, /*sdf*/ nullptr);
        OPENCAL_INFO("PDF fields initialized.");

        // Build inner/outer node lists (requires lattice type + populated distributions)
        OPENCAL_INFO("Building inner/outer node lists...");
        if (!sim.distributions.empty())
        {
            dispatch_by_lattice(sim.distributions[0].lattice_tag, [&](auto lat)
                                {
            using L = typename decltype(lat)::type;
            idx_lists.template build_inner_outer_lattice<L>(
                s.grid.Nx, s.grid.Ny, s.grid.Nz); });
        }

        // ═══ MPI: Fix inner/outer for MPI boundary ═══
        // Cells whose Q-neighbourhood includes an MPI ghost layer must run
        // in B3 (outer collision, AFTER halo_end) — not B2 (inner collision,
        // BEFORE halo data arrives).  We move them from the inner list to the
        // outer list.
#ifdef OPENCAL_ENABLE_MPI
        if (use_mpi) {
            // Collect all MPI ghost cell local indices into a fast-lookup set
            std::unordered_set<core::Index> ghost_set(
                mpi_ghost_cells.begin(), mpi_ghost_cells.end());
            mpi_ghost_cells.clear();  // free memory

            // Collect offsets of MPI boundary directions
            std::vector<domain::CartOffset> mpi_offsets;
            for (auto& [dir, halo] : my_block_info.communication_halos)
                mpi_offsets.push_back(domain::lattice_dir_to_cartesian(dir));

            auto inner_span = idx_lists.inner_nodes();
            std::vector<core::Index> to_outer;

            for (core::Index idx : inner_span) {
                // Compute local coordinates
                core::Index iz = idx / (Ny * Nx);
                core::Index iy = (idx / Nx) % Ny;
                core::Index ix = idx % Nx;
                bool is_mpi_adjacent = false;

                for (auto& off : mpi_offsets) {
                    int nx = static_cast<int>(ix) + off.dx;
                    int ny = static_cast<int>(iy) + off.dy;
                    int nz = static_cast<int>(iz) + off.dz;
                    if (nx < 0 || ny < 0 || nz < 0) continue;
                    core::Index nidx = static_cast<core::Index>(nz) * Ny * Nx
                                     + static_cast<core::Index>(ny) * Nx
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

            OPENCAL_INFO("MPI: reclassified ", static_cast<long long>(to_outer.size()),
                         " inner → outer (MPI boundary adjacency)");
        }
#endif

        // ═══ 3. Collision sweeps ═══

#ifdef OPENCAL_ENABLE_CUDA
        // ── GPU path: upload NeighborOffsets to __constant__ memory ──
        // Must occur AFTER CUDA device is initialised.  Lazy init is not
        // sufficient — cudaMemcpyToSymbol needs an explicit active device.
        if (s.execution.backend >= Backend::Cuda)
        {
            // Ensure CUDA device 0 is active before touching __constant__ memory.
            cudaError_t init_err = cudaSetDevice(0);
            if (init_err != cudaSuccess) {
                OPENCAL_ERROR("cudaSetDevice(0) before gather-offset upload failed: ",
                              cudaGetErrorString(init_err));
            }
            cudaDeviceSynchronize();  // flush any pending async errors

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
            // Flush device to catch any async error from cudaMemcpyToSymbol.
            cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) {
                OPENCAL_ERROR("cudaDeviceSynchronize after gather-offset upload failed: ",
                              cudaGetErrorString(sync_err));
            }
        }
#endif

        auto make_sweep = [&](auto &dyn, auto span) -> std::shared_ptr<core::ISweep>
        {
#ifdef OPENCAL_ENABLE_CUDA
            if (s.execution.backend >= Backend::Cuda)
            {
                // GPU sweep: launcher is set up below in the per-distribution loop
                // Return a placeholder; actual GPU sweep is created separately.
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
                    // Wire ForceView so BGK applies Guo force shift during collision
                    if (d.has_force_field && d.force_view)
                        d.dynamics->set_force_field(&d.force_view.value());
                    // Inject SGS model constants (Cs, Cw, ...) from YAML config
                    if (!dist_specs[i].sgs_params.empty()) {
                        dispatch_by_lattice(d.lattice_tag, [&](auto lat) {
                            using L = typename decltype(lat)::type;
                            if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L,
                                dynamics::sgs::SmagorinskySgs>*>(d.dynamics.get())) {
                                if (auto it = dist_specs[i].sgs_params.find("Cs");
                                    it != dist_specs[i].sgs_params.end())
                                    sgs->sgs_model().set_Cs(static_cast<core::real_t>(
                                        std::get<double>(it->second)));
                            } else if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L,
                                dynamics::sgs::WaleSgs>*>(d.dynamics.get())) {
                                if (auto it = dist_specs[i].sgs_params.find("Cw");
                                    it != dist_specs[i].sgs_params.end())
                                    sgs->sgs_model().set_Cw(static_cast<core::real_t>(
                                        std::get<double>(it->second)));
                            }
                        });
                    }
                }
                else if (!d.scalar_views.empty())
                {
                    // Scalar distribution — needs fluid macro view for velocity
                    auto &fluid_macro = *sim.distributions[0].macro_view;
                    auto &scalar = d.scalar_views.begin()->second;
                    d.dynamics = core::LatticeFactory::create_scalar_dynamics(
                        d.lattice_tag, dist_specs[i].collision_type,
                        d.pdf_view_any, scalar, fluid_macro, d.omega());
                }
            }

            if (!d.dynamics)
                continue;

            // ── Collision sweep registration ──
            // When GPU backend is active, CPU collision sweeps are SKIPPED;
            // the GPU sweep (registered in §3b) does the collision instead.
            // Pre/post-collision hooks and boundaries still run on CPU.
#ifdef OPENCAL_ENABLE_CUDA
            bool const use_gpu = (s.execution.backend == Backend::Cuda);
#else
            bool const use_gpu = false;
#endif
            auto fluid_all = idx_lists.fluid();  // used by pre/post hooks below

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

        // Inject global body force after dynamics creation (e.g., Poiseuille flow)
        if (s.physics.body_force && !sim.distributions.empty() && sim.distributions[0].dynamics)
        {
            sim.distributions[0].dynamics->set_body_force(*s.physics.body_force);
        }

        // ═══ 3b. GPU collision sweeps (Backend::Cuda) ═══
        // Collision runs only over INNER nodes where the offset-based gather
        // is guaranteed safe.  CPU boundaries still run (B1) and modify host
        // PDFs, so we must upload host→device before each collision.
        //
        // DeviceAssembly (§4 of gpu_backend_design.md) groups all device-side
        // data per GPU.  DeviceFieldStorage instances are owned by the assembly,
        // not by launcher lambda captures — stable raw pointers are safe.
#ifdef OPENCAL_ENABLE_CUDA
        // GPU boundary sweep and dispatch data — declared here so they are
        // accessible from both the distribution loop (Phase D.2) and the
        // boundary registration loop (Section 6) below.
        std::vector<std::shared_ptr<backend::GpuBoundarySweep>> gpu_boundary_sweeps;
        struct GpuBoundaryDispatch {
            LatticeTag  lattice_tag = LatticeTag::D2Q9;
            core::real_t* d_pdf  = nullptr;
            core::real_t* d_macro = nullptr;
            const uint8_t* d_flags_ptr = nullptr;
            core::Index N_total = 0;
        };
        std::vector<GpuBoundaryDispatch> gpu_boundary_dispatches;

        if (s.execution.backend == Backend::Cuda)
        {
            int gpu_count = 1;
            {
                auto be = core::get_val_or<int64_t>(*root_view_, "Execution.GpusPerNode", int64_t(1));
                gpu_count = static_cast<int>(be);
            }
            ASSERT_ENSURE(gpu_count >= 1, InvalidArgument,
                          "Execution.GpusPerNode", "GpusPerNode must be >= 1");
            OPENCAL_DEBUG("GPU backend: using ", gpu_count, " GPU(s)");

            using backend::DeviceFieldStorage;
            using backend::DeviceAssembly;

            gpu_boundary_sweeps.clear();
            gpu_boundary_sweeps.reserve(sim.distributions.size());
            gpu_boundary_dispatches.clear();
            gpu_boundary_dispatches.reserve(sim.distributions.size());

            // Collect GPU collision sweeps for pre-observer D2H trigger
            std::vector<std::shared_ptr<backend::GpuCollisionSweep>> gpu_collision_sweeps;
            gpu_collision_sweeps.reserve(sim.distributions.size());

            // ── Phase A: Create DeviceAssemblies (one per GPU) ──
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

            // Upload flag field to device (shared across all GPU boundaries).
            // Each node is 1 byte (uint8_t); used by bounce-back / moving-wall
            // kernels to check whether a neighbour is FLUID.
            uint8_t* d_flags = nullptr;
            {
                std::size_t flag_bytes = static_cast<std::size_t>(num_nodes) * sizeof(uint8_t);
                OPENCAL_CUDA_CHECK(cudaMalloc(&d_flags, flag_bytes),
                                   "compile/cudaMalloc d_flags");
                OPENCAL_CUDA_CHECK(
                    cudaMemcpy(d_flags, sim.flag_field->data(), flag_bytes, cudaMemcpyHostToDevice),
                    "compile/cudaMemcpy d_flags");
            }
            sim.d_flags_guard = std::shared_ptr<uint8_t>(
                d_flags, [](uint8_t* p) { cudaFree(p); });
            OPENCAL_DEBUG("GPU backend: flag field uploaded (", num_nodes, " nodes)");

            // Track per-distribution GPU state for the launcher captures
            struct GpuDistState {
                core::real_t* d_pdf   = nullptr;
                core::real_t* d_macro = nullptr;
                core::real_t* d_force = nullptr;  // may be null
                std::shared_ptr<void>      d_params;
                std::shared_ptr<uint64_t>  d_err_mask;
                std::shared_ptr<core::Index> d_inner_idx;
                const uint8_t* d_flags = nullptr;  // shared flag field (owned by outer scope)
            };

            for (int i = 0; i < static_cast<int>(sim.distributions.size()); ++i)
            {
                auto& d = sim.distributions[i];
                if (!d.dynamics) continue;
                auto& spec = dist_specs[i];

                // Wale is not yet GPU-accelerated (Smagorinsky formula differs
                // — WALE needs velocity gradient tensor invariants).
                // Only Smagorinsky SGS runs on GPU for now.
                bool is_sgs_gpu = (spec.collision_type == "Smagorinsky" || spec.collision_type == "Wale");
                if (spec.collision_type != "BGK" &&
                    spec.collision_type != "TRT" &&
                    spec.collision_type != "MRT" &&
                    spec.collision_type != "Cumulant" &&
                    spec.collision_type != "Regularized" &&
                    !is_sgs_gpu)
                {
                    OPENCAL_INFO("GPU: collision type '", spec.collision_type,
                                 "' not GPU-accelerated; using CPU for '", d.name, "'");
                    continue;
                }

                auto nbytes_pdf   = static_cast<std::size_t>(num_nodes) *
                                    static_cast<std::size_t>(d.pdf_storage->num_components()) *
                                    sizeof(core::real_t);
                auto nbytes_macro = static_cast<std::size_t>(num_nodes) * 4 * sizeof(core::real_t);

                // ── Phase B: Create DeviceDistributions in each DeviceAssembly ──
                // Each GPU gets its own device-side copy of the distribution fields.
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

                // Pin host-side storages (P4).  GPU 0 only — all GPUs share the
                // same host memory, and pinning once is sufficient.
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

                // ── Phase C: Auxiliary device buffers ──
                std::vector<GpuDistState> gpu_states;
                gpu_states.reserve(static_cast<std::size_t>(gpu_count));

                for (int g = 0; g < gpu_count; ++g) {
                    auto& asm_ = sim.device_assemblies[static_cast<std::size_t>(g)];
                    auto& dd = asm_.distributions.back();  // just pushed above
                    GpuDistState st;
                    st.d_pdf   = dd.pdf_storage.data();
                    st.d_macro = dd.macro_storage.data();
                    st.d_force = dd.force_storage ? dd.force_storage->data() : nullptr;
                    st.d_flags = d_flags;  // shared flag field for GPU boundaries

                    // Collision parameters (uploaded once, shared across GPUs for
                    // the same distribution — all GPUs use identical dynamics).
                    // Phase 1: device_params() getters are now available on dynamics
                    // classes; migration from hardcoded defaults is deferred to a
                    // follow-up where simulation.cpp can include the typed headers.
                    {
                        auto& coll_type = spec.collision_type;
                        if (coll_type == "BGK" || coll_type == "Regularized") {
                            backend::DeviceBgkParams hp;
                            hp.omega = d.omega();
                            hp.tau   = d.tau;
                            hp.body_force = core::Vector<core::real_t, 3>{};
                            if (s.physics.body_force)
                                hp.body_force = *s.physics.body_force;
                            auto* raw = backend::upload_device_params(hp);
                            st.d_params = std::shared_ptr<void>(
                                raw, [](void* p) { cudaFree(p); });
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
                            auto* raw = backend::upload_device_params(hp);
                            st.d_params = std::shared_ptr<void>(
                                raw, [](void* p) { cudaFree(p); });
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
                            auto* raw = backend::upload_device_params(hp);
                            st.d_params = std::shared_ptr<void>(
                                raw, [](void* p) { cudaFree(p); });
                        } else if (coll_type == "Cumulant") {
                            backend::DeviceCumulantParams hp;
                            hp.omega_nu   = d.omega();
                            hp.omega_bulk = core::real_t(1.19);
                            hp.omega_3    = core::real_t(1.0);
                            hp.omega_4    = core::real_t(1.0);
                            auto* raw = backend::upload_device_params(hp);
                            st.d_params = std::shared_ptr<void>(
                                raw, [](void* p) { cudaFree(p); });
                        } else if (coll_type == "Smagorinsky") {
                            backend::DeviceSmagorinskyParams hp;
                            hp.Cs         = core::real_t(0.1);  // default Smagorinsky constant
                            hp.base_omega = d.omega();
                            hp.base_tau   = d.tau;
                            dispatch_by_lattice(d.lattice_tag, [&](auto lat) {
                                using L = typename decltype(lat)::type;
                                if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L, dynamics::sgs::SmagorinskySgs>*>(d.dynamics.get())) {
                                    hp.Cs = sgs->sgs_model().Cs();
                                }
                            });
                            auto* raw = backend::upload_device_params(hp);
                            st.d_params = std::shared_ptr<void>(
                                raw, [](void* p) { cudaFree(p); });
                        } else if (coll_type == "Wale") {
                            backend::DeviceWaleParams hp;
                            hp.Cw         = core::real_t(0.5);  // default WALE constant
                            hp.base_omega = d.omega();
                            hp.base_tau   = d.tau;
                            dispatch_by_lattice(d.lattice_tag, [&](auto lat) {
                                using L = typename decltype(lat)::type;
                                if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L, dynamics::sgs::WaleSgs>*>(d.dynamics.get())) {
                                    hp.Cw = sgs->sgs_model().Cw();
                                }
                            });
                            auto* raw = backend::upload_device_params(hp);
                            st.d_params = std::shared_ptr<void>(
                                raw, [](void* p) { cudaFree(p); });
                        } else {
                            // Fallback
                            backend::DeviceBgkParams hp;
                            hp.omega = d.omega();
                            hp.tau   = d.tau;
                            auto* raw = backend::upload_device_params(hp);
                            st.d_params = std::shared_ptr<void>(
                                raw, [](void* p) { cudaFree(p); });
                        }
                    }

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

                    // Inner node index list (shared — same indices for all GPUs of same distribution)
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

                // Host-side references (shared across GPUs)
                auto h_pdf   = d.pdf_storage;
                auto h_macro = d.macro_storage;
                auto h_force = d.force_storage;
                auto lattice_tag = d.lattice_tag;
                auto collision   = spec.collision_type;
                std::size_t sz_pdf   = nbytes_pdf;
                std::size_t sz_macro = nbytes_macro;
                core::Index N_total = num_nodes;
                auto inner_nodes = idx_lists.inner_nodes();
                core::Index N_inner = static_cast<core::Index>(inner_nodes.size());

                OPENCAL_INFO("GPU sweep '", d.name, "': lattice=", lattice_name(lattice_tag),
                             " N_inner=", static_cast<long long>(N_inner));

                // ── Phase D: Build GpuCollisionSweep ──
                auto gpu_sweep = std::make_shared<backend::GpuCollisionSweep>();
                gpu_sweep->set_dynamics(d.dynamics);
                gpu_collision_sweeps.push_back(gpu_sweep);

                // Param uploader: re-uploads DeviceDynamics when dirty flag is set (Phase 2)
                {
                    auto coll_type = spec.collision_type;
                    auto& d_params_shared = gpu_states[0].d_params;  // all GPUs share the same params
                    auto lattice_tag = d.lattice_tag;
                    gpu_sweep->set_param_uploader([&d, d_params_shared, &s, coll_type, lattice_tag]() {
                        if (coll_type == "BGK" || coll_type == "Regularized") {
                            backend::DeviceBgkParams hp;
                            hp.omega = d.omega();
                            hp.tau   = d.tau;
                            hp.body_force = core::Vector<core::real_t, 3>{};
                            if (s.physics.body_force)
                                hp.body_force = *s.physics.body_force;
                            cudaMemcpy(d_params_shared.get(), &hp, sizeof(backend::DeviceBgkParams),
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
                            cudaMemcpy(d_params_shared.get(), &hp, sizeof(backend::DeviceTrtParams),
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
                            cudaMemcpy(d_params_shared.get(), &hp, sizeof(backend::DeviceMrtParams),
                                      cudaMemcpyHostToDevice);
                        } else if (coll_type == "Cumulant") {
                            backend::DeviceCumulantParams hp;
                            hp.omega_nu   = d.omega();
                            hp.omega_bulk = core::real_t(1.19);
                            hp.omega_3    = core::real_t(1.0);
                            hp.omega_4    = core::real_t(1.0);
                            cudaMemcpy(d_params_shared.get(), &hp, sizeof(backend::DeviceCumulantParams),
                                      cudaMemcpyHostToDevice);
                        } else if (coll_type == "Smagorinsky") {
                            backend::DeviceSmagorinskyParams hp;
                            hp.Cs         = core::real_t(0.1);
                            hp.base_omega = d.omega();
                            hp.base_tau   = d.tau;
                            dispatch_by_lattice(lattice_tag, [&](auto lat) {
                                using L = typename decltype(lat)::type;
                                if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L, dynamics::sgs::SmagorinskySgs>*>(d.dynamics.get())) {
                                    hp.Cs = sgs->sgs_model().Cs();
                                }
                            });
                            cudaMemcpy(d_params_shared.get(), &hp, sizeof(backend::DeviceSmagorinskyParams),
                                      cudaMemcpyHostToDevice);
                        } else if (coll_type == "Wale") {
                            backend::DeviceWaleParams hp;
                            hp.Cw         = core::real_t(0.5);
                            hp.base_omega = d.omega();
                            hp.base_tau   = d.tau;
                            dispatch_by_lattice(lattice_tag, [&](auto lat) {
                                using L = typename decltype(lat)::type;
                                if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L, dynamics::sgs::WaleSgs>*>(d.dynamics.get())) {
                                    hp.Cw = sgs->sgs_model().Cw();
                                }
                            });
                            cudaMemcpy(d_params_shared.get(), &hp, sizeof(backend::DeviceWaleParams),
                                      cudaMemcpyHostToDevice);
                        }
                    });
                }

                // ── Phase D.2: Create per-distribution GpuBoundarySweep ──
                // Boundaries that run on GPU (BounceBack, MovingWall, Periodic)
                // are collected here and dispatched before inner collision on
                // the same stream — no explicit sync needed.
                auto gpu_boundary_sweep = std::make_shared<backend::GpuBoundarySweep>();
                gpu_boundary_sweeps.push_back(gpu_boundary_sweep);

                // Store boundary dispatch data for the boundaries section below.
                // Uses GPU 0's device pointers (all GPUs share the same boundary
                // kernels on the same stream for simplicity).
                {
                    GpuBoundaryDispatch bd;
                    bd.lattice_tag  = lattice_tag;
                    bd.d_pdf        = gpu_states[0].d_pdf;
                    bd.d_macro      = gpu_states[0].d_macro;
                    bd.d_flags_ptr  = gpu_states[0].d_flags;
                    bd.N_total      = N_total;
                    gpu_boundary_dispatches.push_back(bd);
                }

                // ── Phase E: Register GPU launchers ──
                // Force clearing byte counts (per GPU, per distribution)
                std::size_t force_bytes_gpu = 0;
                if (gpu_states[0].d_force)
                    force_bytes_gpu = static_cast<std::size_t>(num_nodes) * 3 * sizeof(core::real_t);

                for (int g = 0; g < gpu_count; ++g) {
                    auto& asm_ = sim.device_assemblies[static_cast<std::size_t>(g)];
                    auto& st = gpu_states[static_cast<std::size_t>(g)];

                    // Launcher captures raw device pointers (stable — owned by DeviceAssembly
                    // which lives in sim.device_assemblies for the simulation lifetime).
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

                        // Clear force field on device (P5)
                        if (d_force && force_bytes_gpu > 0)
                            cudaMemsetAsync(d_force, 0, force_bytes_gpu, stream);

                        // H2D: CPU boundaries modified host PDF → upload to device.
                        // Since boundaries are now on GPU, we disable this to avoid overwriting GPU boundary writes.
                        // cudaMemcpyAsync(d_pdf, h_pdf->data(),
                        //                 sz_pdf, cudaMemcpyHostToDevice, stream);

                        cudaMemsetAsync(d_err_mask.get(), 0, sizeof(uint64_t), stream);

                        backend::launch_gpu_collision(
                            lattice_tag, collision,
                            d_pdf, d_macro, d_force,
                            d_params.get(), d_err_mask.get(),
                            d_inner_idx.get(), N_inner, N_total,
                            parity, stream);

                        // D2H is deferred to GpuDataFetchPolicy (on-demand, Phase 2).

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

                // ── Phase E.2: Register fetch callbacks for on-demand D2H ──
                // Captures GPU 0's device + host pointers + stream.  Observer /
                // checkpoint code calls fetch_policy().fetch_*_if_needed() to
                // pull data from device only when required.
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

            // ── Flush all pending device operations before leaving compile() ──
            // DeviceFieldStorage::from_host() uses cudaMemcpyAsync on the default
            // stream; boundary d_indices and d_flags use synchronous cudaMemcpy.
            // A device-wide synchronize ensures every upload is visible to kernels
            // launched later on non-default streams.
            {
                cudaError_t sync_err = cudaDeviceSynchronize();
                if (sync_err != cudaSuccess) {
                    OPENCAL_ERROR("cudaDeviceSynchronize after GPU compile failed: ",
                                  cudaGetErrorString(sync_err));
                }
            }

            // Register pre-observer D2H trigger (P1+P2+P7).
            // When any observer is about to run, this callback fetches macro
            // (and optionally PDF) from device to host via GpuDataFetchPolicy.
            // Only fetches when data is actually dirty (i.e. after kernel execution).
            sim.scheduler->set_pre_observer_callback(
                [gpu_collision_sweeps]() {
                    bool any_macro = false, any_pdf = false;
                    for (auto& sw : gpu_collision_sweeps) {
                        if (!sw) continue;
                        // Always fetch macro (conservative — most observers need it).
                        // PDF is fetched only when explicitly requested (e.g. checkpoint).
                        sw->fetch_policy().fetch_macro_if_needed();
                    }
                });
        }
#endif

        // ═══ 4. Interactions ═══
        InteractionRegistry ir;
        ir.apply(sim, model_->coupling_specs());

        // ═══ 5. Mixture velocity (lazy — only when >= 2 fluid distributions) ═══
        if (sim.fluid_count() >= 2)
        {
            sim.mixture_velocity_storage = std::make_shared<domain::FieldStorage>(num_nodes, 4);
            sim.mixture_velocity.emplace(*sim.mixture_velocity_storage,
                                         s.grid.Nx, s.grid.Ny, s.grid.Nz,
                                         s.grid.per_x, s.grid.per_y, s.grid.per_z);
        }

        // ═══ 6. Boundaries ═══
        // For GPU backend: BounceBack, MovingWall, and Periodic are handled by
        // GPU boundary kernels.  Other types (inlet/outlet) fall through to CPU.
        for (const auto &zd : prep.zones)
        {
            // Skip material-only zones (no boundary condition)
            if (zd.boundary_kind.empty())
                continue;

            auto indices = idx_lists.get_nodes(zd.flag_type);
            if (indices.empty())
                continue;

            auto vec = std::vector<core::Index>(indices.begin(), indices.end());

#ifdef OPENCAL_ENABLE_CUDA
            bool use_gpu_boundaries = (s.execution.backend == Backend::Cuda);

            if (use_gpu_boundaries) {
                // ── GPU boundary path via Registry (Phase 2) ──
                auto lattice_tag = sim.distributions[0].lattice_tag;
                auto* entry = backend::GpuBoundaryRegistry::instance().find(
                    zd.boundary_kind.c_str(), lattice_tag);

                if (entry && !gpu_boundary_sweeps.empty()) {
                    // Upload boundary node indices to device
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

                    // Per-zone params upload
                    void* d_boundary_params = nullptr;
                    if (zd.boundary_kind == "MovingWall") {
                        auto vel = core::Vector<core::real_t, 3>{
                            static_cast<core::real_t>(zd.velocity[0]),
                            static_cast<core::real_t>(zd.velocity[1]),
                            static_cast<core::real_t>(zd.velocity[2])
                        };
                        OPENCAL_CUDA_CHECK(
                            cudaMalloc(&d_boundary_params, sizeof(vel)),
                            "boundary/cudaMalloc d_boundary_params");
                        OPENCAL_CUDA_CHECK(
                            cudaMemcpy(d_boundary_params, &vel, sizeof(vel),
                                       cudaMemcpyHostToDevice),
                            "boundary/cudaMemcpy d_boundary_params");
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

                    // Register to all GPU-compatible distributions' boundary sweeps
                    for (std::size_t di = 0; di < gpu_boundary_sweeps.size(); ++di) {
                        auto& bs = gpu_boundary_sweeps[di];
                        auto& bd = gpu_boundary_dispatches[di];

                        auto d_idx_ptr = std::shared_ptr<core::Index>(
                            d_indices, [](core::Index* p) { cudaFree(p); });
                        auto d_param_ptr = std::shared_ptr<void>(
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
                    // ═══ CPU fallback (Registry miss or no GPU sweeps) ═══
                    OPENCAL_DEBUG("GPU boundary '{}' not in Registry, using CPU fallback", zd.boundary_kind);
                    // ── CPU fallback ──
                    dispatch_by_lattice(lattice_tag, [&](auto lat) {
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
                // ── CPU boundary path (original) ──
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
        // Register GPU boundary sweeps to Scheduler Phase B1.
        // These run before inner collision on the same stream.
        for (auto& gbs : gpu_boundary_sweeps) {
            if (gbs && gbs->count() > 0)
                sim.scheduler->add_boundary_sweep(gbs, "gpu_boundary");
        }
#endif

        // ═══ 7. Observers ═══
        for (const auto &obs_spec : s.execution.observers)
        {
            core::Index interval = static_cast<core::Index>(
                param_get<int64_t>(obs_spec.params, "interval", int64_t(100)));
            auto path_it = obs_spec.params.find("output_path");
            std::string out_path = (path_it != obs_spec.params.end() && std::holds_alternative<std::string>(path_it->second))
                                       ? std::get<std::string>(path_it->second)
                                       : obs_spec.type + ".csv";

            std::shared_ptr<core::IObserver> obs;

            // ── Build the right config type per observer ──────────────────
            if (obs_spec.type == "PerformanceObserver")
            {
                sim.scheduler->perf_registry().set_active_nodes(s.grid.num_nodes());
                core::PerformanceObserverConfig c;
                c.reg = static_cast<void *>(&sim.scheduler->perf_registry());
                c.output_path = out_path;
                c.num_nodes = s.grid.num_nodes();
                c.interval = interval;
                obs = core::ComponentFactory<core::IObserver, const core::ObserverConfig &>::instance().create("PerformanceObserver", static_cast<const core::ObserverConfig &>(c));
            }
            else if (obs_spec.type == "KineticEnergy" || obs_spec.type == "Enstrophy" ||
                     obs_spec.type == "PointProbe" || obs_spec.type == "LineProbe" ||
                     obs_spec.type == "MassFlowRate" || obs_spec.type == "FlowRate" ||
                     obs_spec.type == "TimeAveragedField" || obs_spec.type == "CuttingPlane")
            {
                // MacroObserver-based: inject MacroView reference
                core::MacroObserverConfig c;
                c.interval = interval;
                c.output_path = out_path;
                c.macro = sim.distributions.empty() ? nullptr : &*sim.distributions[0].macro_view;
                if (obs_spec.type == "PointProbe")
                {
                    core::PointProbeConfig pc;
                    pc.interval = interval;
                    pc.output_path = out_path;
                    pc.macro = c.macro;
                    pc.probe_idx = static_cast<core::Index>(param_get<int64_t>(obs_spec.params, "probe_idx", int64_t(0)));
                    obs = core::ComponentFactory<core::IObserver, const core::ObserverConfig &>::instance().create(obs_spec.type, static_cast<const core::ObserverConfig &>(pc));
                }
                else if (obs_spec.type == "LineProbe")
                {
                    core::NodeListObserverConfig nc;
                    nc.interval = interval;
                    nc.output_path = out_path;
                    nc.macro = c.macro;
                    obs = core::ComponentFactory<core::IObserver, const core::ObserverConfig &>::instance().create(obs_spec.type, static_cast<const core::ObserverConfig &>(nc));
                }
                else if (obs_spec.type == "MassFlowRate")
                {
                    core::MassFlowRateConfig mc;
                    mc.interval = interval;
                    mc.output_path = out_path;
                    mc.macro = c.macro;
                    mc.flag_field = &*sim.flag_field;
                    mc.normal_dir = static_cast<int>(param_get<int64_t>(obs_spec.params, "normal_dir", int64_t(0)));
                    obs = core::ComponentFactory<core::IObserver, const core::ObserverConfig &>::instance().create(obs_spec.type, static_cast<const core::ObserverConfig &>(mc));
                }
                else if (obs_spec.type == "FlowRate")
                {
                    core::FlowRateConfig fc;
                    fc.interval = interval;
                    fc.output_path = out_path;
                    fc.macro = c.macro;
                    fc.face_area = 1.0;
                    fc.normal = core::Vector<core::real_t, 3>{1, 0, 0};
                    obs = core::ComponentFactory<core::IObserver, const core::ObserverConfig &>::instance().create(obs_spec.type, static_cast<const core::ObserverConfig &>(fc));
                }
                else if (obs_spec.type == "TimeAveragedField")
                {
                    core::TimeAveragedFieldConfig tc;
                    tc.interval = interval;
                    tc.output_path = out_path;
                    tc.macro = c.macro;
                    tc.Nx = s.grid.Nx;
                    tc.Ny = s.grid.Ny;
                    tc.Nz = s.grid.Nz;
                    tc.start_step = static_cast<core::Index>(param_get<int64_t>(obs_spec.params, "start_step", int64_t(1000)));
                    obs = core::ComponentFactory<core::IObserver, const core::ObserverConfig &>::instance().create(obs_spec.type, static_cast<const core::ObserverConfig &>(tc));
                }
                else if (obs_spec.type == "CuttingPlane")
                {
                    core::CuttingPlaneConfig cc;
                    cc.interval = interval;
                    cc.output_path = out_path;
                    cc.macro = c.macro;
                    cc.Nx = s.grid.Nx;
                    cc.Ny = s.grid.Ny;
                    cc.Nz = s.grid.Nz;
                    cc.plane_axis = static_cast<int>(param_get<int64_t>(obs_spec.params, "plane_axis", int64_t(2)));
                    cc.plane_pos = static_cast<core::Index>(param_get<int64_t>(obs_spec.params, "plane_pos", int64_t(0)));
                    obs = core::ComponentFactory<core::IObserver, const core::ObserverConfig &>::instance().create(obs_spec.type, static_cast<const core::ObserverConfig &>(cc));
                }
                else
                {
                    obs = core::ComponentFactory<core::IObserver, const core::ObserverConfig &>::instance().create(obs_spec.type, static_cast<const core::ObserverConfig &>(c));
                }
            }
            else if (obs_spec.type == "StrouhalNumber")
            {
                core::StrouhalNumberConfig c;
                c.interval = interval;
                c.output_path = out_path;
                c.ref_length = static_cast<core::real_t>(param_get<double>(obs_spec.params, "ref_length", 1.0));
                c.ref_vel = static_cast<core::real_t>(param_get<double>(obs_spec.params, "ref_vel", 1.0));
                c.window_size = static_cast<core::Index>(param_get<int64_t>(obs_spec.params, "window_size", int64_t(500)));
                obs = core::ComponentFactory<core::IObserver, const core::ObserverConfig &>::instance().create(obs_spec.type, static_cast<const core::ObserverConfig &>(c));
            }
            else if (obs_spec.type == "ForceCoefficients" || obs_spec.type == "MomentumExchangeForce" || obs_spec.type == "MomentumExchange")
            {
                // PdfObserver-based: requires PdfView + boundary_indices injection.
                if (sim.distributions.empty())
                {
                    OPENCAL_WARN("Observer '", obs_spec.type, "' requires a distribution — skipping.");
                    continue;
                }

                // Collect boundary indices from all solid (BounceBack) zones.
                // For a cylinder-flow setup this captures the body surface nodes;
                // domain-wall contributions to the x-force are negligible for Cd.
                std::vector<core::Index> boundary_nodes;
                for (const auto &zd : prep.zones)
                {
                    if (zd.boundary_kind == "BounceBack")
                    {
                        auto indices = idx_lists.get_nodes(zd.flag_type);
                        boundary_nodes.insert(boundary_nodes.end(), indices.begin(), indices.end());
                    }
                }

                if (boundary_nodes.empty())
                {
                    OPENCAL_WARN("Observer '", obs_spec.type, "': no BounceBack boundary nodes — skipping.");
                    continue;
                }

                OPENCAL_INFO("Observer '", obs_spec.type, "': collected ",
                             static_cast<long long>(boundary_nodes.size()),
                             " boundary nodes from BounceBack zones.");

                // Read force-coefficient params from YAML (populated by from_view above).
                core::real_t flow_dir_x = static_cast<core::real_t>(
                    param_get<double>(obs_spec.params, "flow_dir_x", 1.0));
                core::real_t flow_dir_y = static_cast<core::real_t>(
                    param_get<double>(obs_spec.params, "flow_dir_y", 0.0));
                core::real_t flow_dir_z = static_cast<core::real_t>(
                    param_get<double>(obs_spec.params, "flow_dir_z", 0.0));
                core::real_t ref_area = static_cast<core::real_t>(
                    param_get<double>(obs_spec.params, "ref_area", 1.0));
                core::real_t ref_vel = static_cast<core::real_t>(
                    param_get<double>(obs_spec.params, "ref_velocity", 1.0));

                // Create the observer directly (bypass ComponentFactory to preserve
                // the correct Lattice type — the factory only remembers the last
                // registered lattice variant).
                dispatch_by_lattice(sim.distributions[0].lattice_tag, [&](auto lat)
                {
                    using L = typename decltype(lat)::type;
                    auto &pdfs = sim.distributions[0].pdf_view<L>();

                    if (obs_spec.type == "ForceCoefficients")
                    {
                        // Build L::D-dimensional flow direction vector inside the
                        // lattice dispatch so the dimension always matches.
                        core::Vector<core::real_t, L::D> flow_dir{};
                        if constexpr (L::D >= 1) flow_dir[0] = flow_dir_x;
                        if constexpr (L::D >= 2) flow_dir[1] = flow_dir_y;
                        if constexpr (L::D >= 3) flow_dir[2] = flow_dir_z;

                        obs = std::make_shared<observers::ForceCoefficients<L>>(
                            pdfs, boundary_nodes, interval, out_path,
                            flow_dir, ref_area, ref_vel);
                    }
                    else
                    {
                        obs = std::make_shared<observers::MomentumExchangeForce<L>>(
                            pdfs, boundary_nodes, interval, out_path);
                    }
                });
            }
            else
            {
                // Generic fallback — base ObserverConfig only (for observers that need no injection)
                core::ObserverConfig c;
                c.interval = interval;
                c.output_path = out_path;
                obs = core::ComponentFactory<core::IObserver, const core::ObserverConfig &>::instance().create(obs_spec.type, c);
            }

            if (obs) {
                OPENCAL_DEBUG("Observer '", obs_spec.type, "' registered at interval=", interval);
                sim.scheduler->add_periodic_observer(std::move(obs), interval);
            } else {
                OPENCAL_WARN("Observer type '", obs_spec.type,
                             "' not found in ComponentFactory \u2014 observer will NOT run. "
                             "Check that the observer is registered before compile().");
            }
        }

        // Convergence
        std::visit([&](auto &config)
                   {
        using T = std::decay_t<decltype(config)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            // convergence disabled
        } else if constexpr (std::is_same_v<T, AbsoluteConvergence>) {
            // Need MacroView for convergence monitor — use distribution 0
            if (!sim.distributions.empty() && sim.distributions[0].macro_view) {
                auto cm = std::make_shared<pipeline::ConvergenceMonitor>(
                    *sim.distributions[0].macro_view, sim.distributions[0].d(),
                    static_cast<core::Index>(config.interval), config.tolerance);
                cm->set_warmup_steps(200);
                sim.scheduler->add_periodic_observer(cm, static_cast<core::Index>(config.interval));
                sim.conv_monitor_ = cm;
            }
        } else if constexpr (std::is_same_v<T, TrendConvergence>) {
            if (!sim.distributions.empty() && sim.distributions[0].macro_view) {
                auto cm = std::make_shared<pipeline::ConvergenceMonitor>(
                    *sim.distributions[0].macro_view, sim.distributions[0].d(),
                    static_cast<core::Index>(config.interval), 1e-6);
                cm->enable_trend_mode(config.factor, 3, static_cast<core::Index>(config.warmup));
                sim.scheduler->add_periodic_observer(cm, static_cast<core::Index>(config.interval));
                sim.conv_monitor_ = cm;
            }
        } else if constexpr (std::is_same_v<T, StatisticsConvergence>) {
            auto fluid_span = idx_lists.fluid();
            if (!sim.distributions.empty() && sim.distributions[0].macro_view && !fluid_span.empty()) {
                auto sm = std::make_shared<pipeline::StatisticsConvergenceMonitor>(
                    *sim.distributions[0].macro_view,
                    core::span<const core::Index>(fluid_span.data(), fluid_span.size()),
                    static_cast<core::Index>(config.interval),
                    static_cast<core::Index>(config.window_size),
                    config.tolerance);
                sim.scheduler->add_periodic_observer(sm, static_cast<core::Index>(config.interval));
                sim.stats_conv_monitor_ = sm;
            }
        } }, s.execution.convergence);

        // ═══ 7.5 MPI: Halo exchange ═══
#ifdef OPENCAL_ENABLE_MPI
        if (use_mpi && !local_domain.blocks.empty()) {
            auto transport = communication::create_transport(local_domain.blocks);
            auto pack_mode = core::get_val_or<std::string>(*root_view_,
                "Execution.Communication.PdfMode", std::string("FullPdf"));
            auto pack_strat = communication::create_pack_strategy(pack_mode);

            // Create the halo exchange with a reference to sim.
            // sim must outlive the halo exchange (it does — same scope).
            auto halo_xchg = std::make_shared<communication::MpiHaloExchange>();
            halo_xchg->init(std::move(local_domain), sim,
                            std::move(transport), std::move(pack_strat));

            sim.scheduler->set_halo_exchange(
                [halo_xchg](int p) { halo_xchg->begin(p); },
                [halo_xchg]()      { halo_xchg->end(); });
            OPENCAL_INFO("MPI: halo exchange registered");
        }
#endif

        // ═══ 8. Diagnostic dashboard ═══
        {
            OPENCAL_INFO("── Diagnostic Dashboard ──");
            OPENCAL_INFO("  Grid: ", static_cast<long long>(s.grid.Nx), " × ",
                         static_cast<long long>(s.grid.Ny), " × ",
                         static_cast<long long>(s.grid.Nz),
                         "  nodes=", static_cast<long long>(num_nodes));
            OPENCAL_INFO("  Distributions: ", static_cast<int>(sim.distributions.size()));
            for (auto &d : sim.distributions)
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

        // ═══ 9. Escape hatch ═══
        model_->assemble(sim, s);

        OPENCAL_INFO("Compilation complete: '", s.name, "'");
        return sim;
    }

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
                e.convergence = std::monostate{};
            }
            else
            {
                std::string mode = core::get_val_or<std::string>(cv_val, "Mode", "Absolute");
                core::Index interval = static_cast<core::Index>(
                    core::get_val_or<int64_t>(cv_val, "Interval", 100));
                if (mode == "Statistics")
                {
                    e.convergence = StatisticsConvergence{
                        static_cast<core::Index>(core::get_val_or<int64_t>(cv_val, "WindowSize", 20)),
                        core::get_val_or<core::real_t>(cv_val, "Tolerance", 1e-5), interval};
                }
                else if (mode == "Trend")
                {
                    e.convergence = TrendConvergence{
                        core::get_val_or<core::real_t>(cv_val, "Factor", 0.1),
                        static_cast<core::Index>(core::get_val_or<int64_t>(cv_val, "Warmup", 200)), interval};
                }
                else
                {
                    e.convergence = AbsoluteConvergence{
                        core::get_val_or<core::real_t>(cv_val, "Tolerance", 1e-6), interval};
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
                        // flow_dir: array of 3 floats → store as flow_dir_x/y/z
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
