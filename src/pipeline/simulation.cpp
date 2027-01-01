// ============================================================================
//  simulation.cpp — facade: lifecycle + run loop only
// ============================================================================
//
//  Compilation lives in compile_case.cpp.  This file deliberately contains no
//  preprocessing, MPI, storage or scheme-building code.

#include <OpenCAL/pipeline/simulation.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/run_status.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_ibm.cuh>
#include <OpenCAL/backend/gpu_memory.hpp>
#endif
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/dynamics/ibm/ibm_sweep.hpp>
#include <OpenCAL/interfaces/IForceFieldHost.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/interfaces/ISweepHost.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/checkpoint.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/representation/moment/state.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <paramweave/parameter.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "compile_case.hpp"

namespace opencal
{
    namespace
    {
        /// Moment 宏观场是双缓冲的：Swap 之后当前层换到另一块缓冲，且该层就是
        /// 碰撞的权威输入。IBM 的 MDF 子迭代需要可写的速度工作区，因此每步把
        /// 当前层速度拷进扫部自有的 scratch，再把只读的 rho 与 scratch 速度交给
        /// 强制核；真正的耦合通过逐节点体力场进入碰撞，不在 PreCollision 阶段
        /// 改写已提交层的宏观量。
        template <int D>
        dynamics::ibm::IbmSweep::MacroPointerResolver make_moment_macro_resolver(
            SimulationAssembly::Distribution &dist, core::Index expected_nodes,
            std::function<void()> sync_before_read)
        {
            auto &state = dist.moment_state<D>();
            auto storage = state.shared_storage();
            ASSERT_ENSURE(storage != nullptr, InvalidArgument, "ImmersedBody",
                          "moment distribution has no storage");
            const core::Index nodes = storage->num_nodes();
            ASSERT_ENSURE(nodes == expected_nodes, InvalidArgument, "ImmersedBody",
                          "moment storage node count does not match the block dimensions");
            struct Scratch
            {
                std::shared_ptr<representation::moment::MomentStorage<D>> storage;
                std::vector<core::real_t> ux;
                std::vector<core::real_t> uy;
                std::vector<core::real_t> uz;
            };
            auto scratch = std::make_shared<Scratch>();
            scratch->storage = std::move(storage);
            scratch->ux.assign(static_cast<std::size_t>(nodes), core::real_t(0));
            scratch->uy.assign(static_cast<std::size_t>(nodes), core::real_t(0));
            if constexpr (D >= 3)
                scratch->uz.assign(static_cast<std::size_t>(nodes), core::real_t(0));
            return [scratch, nodes,
                    sync_before_read =
                        std::move(sync_before_read)]() -> dynamics::ibm::IbmSweep::MacroPointers
            {
                if (sync_before_read)
                    sync_before_read();
                auto &macro = scratch->storage->current().macro;
                const core::Index stride = macro.padded_nodes();
                auto *base = macro.data();
                std::copy_n(base + stride, nodes, scratch->ux.data());
                std::copy_n(base + 2 * stride, nodes, scratch->uy.data());
                if constexpr (D >= 3)
                    std::copy_n(base + 3 * stride, nodes, scratch->uz.data());
                dynamics::ibm::IbmSweep::MacroPointers pointers;
                pointers.rho = base;
                pointers.ux = scratch->ux.data();
                pointers.uy = scratch->uy.data();
                if constexpr (D >= 3)
                    pointers.uz = scratch->uz.data();
                return pointers;
            };
        }
    } // namespace

    bool SimulationAssembly::BlockState::node_in_material_zone(
        core::Index node_index, const preprocessing::ZoneDescriptor &zone) const
    {
        if (material_table == nullptr || node_index >= material_ids.size())
            return false;
        const int16_t material = material_ids[node_index];
        if (material < 0 || static_cast<std::size_t>(material) >= material_table->size())
            return false;
        const std::string key = zone.material_name.empty() ? zone.name : zone.material_name;
        return (*material_table)[static_cast<std::size_t>(material)].name == key;
    }

    namespace
    {
        /// Infers the lattice from YAML: explicit Physics.Lattice first, then
        /// the Domain/Zones geometry (3D → D3Q19/D3Q27, 2D → D2Q9).
        LatticeTag detect_lattice(cfg::View root_view)
        {
            const auto explicit_str =
                paramweave::get_if_present<paramweave::PhysicsLatticeKey>(root_view);
            if (explicit_str && !explicit_str->empty())
            {
                if (*explicit_str == "D2Q5")
                    return LatticeTag::D2Q5;
                if (*explicit_str == "D2Q9")
                    return LatticeTag::D2Q9;
                if (*explicit_str == "D3Q7")
                    return LatticeTag::D3Q7;
                if (*explicit_str == "D3Q19")
                    return LatticeTag::D3Q19;
                if (*explicit_str == "D3Q27")
                    return LatticeTag::D3Q27;
            }

            bool is_3d = false;
            {
                const auto size = core::Vector<core::real_t, 3>::from_config(
                    paramweave::get_or_default<paramweave::DomainSizeKey>(root_view));
                is_3d = size[2] > 0.0f;
            }

            auto zones_obj = paramweave::get_if_present<paramweave::ZonesKey>(root_view);
            if (zones_obj)
            {
                auto zones_arr = zones_obj->array_view();
                if (zones_arr && zones_arr->size() > 0)
                {
                    core::real_t vmin_z = 1e30f, vmax_z = -1e30f;
                    bool has_geometry = false;
                    // A triangle mesh is a 3D solid regardless of its extent
                    // along z; re-reading the file here just to measure it
                    // would parse a large mesh twice before compilation.
                    bool has_mesh = false;
                    for (size_t i = 0; i < zones_arr->size(); ++i)
                    {
                        auto zv = zones_obj->at(i);
                        if (!zv)
                            continue;
                        auto gt = paramweave::get_if_present<paramweave::ZonesAnyGeometryTypeKey>(
                            zv.value());
                        if (!gt || *gt == "Plane")
                            continue;

                        has_geometry = true;
                        if (*gt == "Box")
                        {
                            const auto lower = core::Vector<core::real_t, 3>::from_config(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryMinKey>(
                                    zv.value())
                                    .value_or(std::vector<double>{}));
                            const auto upper = core::Vector<core::real_t, 3>::from_config(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryMaxKey>(
                                    zv.value())
                                    .value_or(std::vector<double>{}));
                            vmin_z = std::min(vmin_z, lower[2]);
                            vmax_z = std::max(vmax_z, upper[2]);
                        }
                        else if (*gt == "Sphere")
                        {
                            const auto c = core::Vector<core::real_t, 3>::from_config(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryCenterKey>(
                                    zv.value())
                                    .value_or(std::vector<double>{}));
                            const core::real_t r = static_cast<core::real_t>(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryRadiusKey>(
                                    zv.value())
                                    .value_or(0.0));
                            vmin_z = std::min(vmin_z, c[2] - r);
                            vmax_z = std::max(vmax_z, c[2] + r);
                        }
                        else if (*gt == "Cylinder")
                        {
                            const auto c = core::Vector<core::real_t, 3>::from_config(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryCenterKey>(
                                    zv.value())
                                    .value_or(std::vector<double>{}));
                            const core::real_t h = static_cast<core::real_t>(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryHeightKey>(
                                    zv.value())
                                    .value_or(0.0));
                            vmin_z = std::min(vmin_z, c[2] - h * 0.5f);
                            vmax_z = std::max(vmax_z, c[2] + h * 0.5f);
                        }
                        else if (*gt == "STL")
                        {
                            has_mesh = true;
                        }
                    }
                    if ((has_geometry && (vmax_z - vmin_z) > 1e-6f) || has_mesh)
                        is_3d = true;
                }
            }

            if (is_3d)
            {
                // The moment representation advances D3Q27; the distribution
                // path keeps its historical D3Q19 default.
                const std::string representation =
                    paramweave::get_or_default<paramweave::PhysicsRepresentationKey>(root_view);
                return representation == "Moment" ? LatticeTag::D3Q27 : LatticeTag::D3Q19;
            }

            return LatticeTag::D2Q9;
        }

        /// Creates the model selected by Physics.Model; the lattice is inferred
        /// from the case.  Unregistered pairs fail with a configuration error.
        std::unique_ptr<IPhysicsModel> create_model(const std::string &model_name,
                                                    cfg::View full_config)
        {
            const LatticeTag tag = detect_lattice(full_config);
            auto model =
                ModelRegistry::instance().try_create(ModelKey{model_name, tag}, full_config);
            if (model)
                return model;

            // Distinguish "unknown model" from "model does not support this
            // lattice" for the configuration error.  Only the failure path
            // scans the keys.
            const auto keys = ModelRegistry::instance().keys();
            const bool name_known = std::any_of(keys.begin(), keys.end(), [&](const ModelKey &key)
                                                { return std::get<0>(key) == model_name; });
            if (!name_known)
            {
                OPENCAL_ERROR("ModelRegistry: Model '", model_name, "' not found.");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Model",
                              "Model not found in registry");
                return nullptr;
            }

            OPENCAL_ERROR("ModelRegistry: Model '", model_name,
                          "' does not support the requested lattice type.");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Lattice",
                          "Lattice type not supported by model");
            return nullptr;
        }
    } // namespace

    Simulation Simulation::init(cfg::View root_view, const std::string &name,
                                const std::string &output_dir)
    {
        // Thin common config: typed values every stage shares, plus the
        // raw root view that components read their own parameters from.
        Config config = Config::setup(root_view, name);

        ASSERT_ENSURE(pipeline::SchemeRegistry::instance().contains(config.representation),
                      ConfigValidationFailed, "Physics.Representation",
                      "No scheme builder for the selected representation");

        Simulation sim;
        sim.config_ = std::move(config);
        sim.output_dir_ = output_dir;

        namespace fs = std::filesystem;
        fs::create_directories(sim.output_dir_);
        init_lbm_logger(sim.output_dir_ + "/" + sim.config_.name + ".log");
        OPENCAL_INFO("=== Case: ", sim.config_.name, " ===");

        sim.compile();

        // Restore before the initial observation so the first output row and
        // every later step start from the snapshot's clock.
        if (sim.config_.checkpoint.restart)
        {
            if (sim.restore_checkpoint())
                OPENCAL_INFO("Restarted from checkpoint at step ",
                             static_cast<long long>(sim.assembly_->driver->current_step()));
            else
                OPENCAL_WARN("Execution.Checkpoint.Restart is set but no checkpoint "
                             "was found; starting from step 0");
        }

        // Publish the committed initial state so interval observers record
        // step 0 exactly once.
        auto &assembly = *sim.assembly_;
        if (assembly.scheme)
            assembly.driver->observe_initial(assembly.scheme->step_index(),
                                             assembly.scheme->current_parity());

        // PDF 负载只在真正读分布函数的观察器命中时抓取，所以这里始终允许；
        // 用 Execution.Checkpoint 的开关去门控会让其他需要 PDF 的观察器静默
        // 拿到过期主机数据。
        assembly.driver->enable_pdf_fetch();

        if (sim.config_.checkpoint.enabled)
        {
            assembly.driver->add_observer(std::make_shared<pipeline::CheckpointObserver>(
                                              assembly, sim.config_.checkpoint, sim.output_dir_),
                                          sim.config_.checkpoint.interval);
        }

        sim.timer_.start();
        return sim;
    }

    std::shared_ptr<dynamics::ibm::IbmSweep> Simulation::attach_immersed_body(
        const ImmersedBodySpec &spec)
    {
        ASSERT_ENSURE(assembly_ != nullptr, InvalidArgument, "Simulation",
                      "attach_immersed_body() on a moved-from Simulation");
        ASSERT_ENSURE(spec.dimension == 2 || spec.dimension == 3, InvalidArgument, "ImmersedBody",
                      "immersed body dimension must be 2 or 3");
        ASSERT_ENSURE(spec.radius > core::real_t(0), InvalidArgument, "ImmersedBody",
                      "immersed body radius must be positive");
        ASSERT_ENSURE(spec.iterations > 0, InvalidArgument, "ImmersedBody",
                      "immersed body iterations must be positive");
        ASSERT_ENSURE(spec.block_index < assembly_->blocks.size(), InvalidArgument, "ImmersedBody",
                      "immersed body block index out of range");
        auto &block = assembly_->blocks[spec.block_index];
        ASSERT_ENSURE(spec.distribution_index < block.distributions.size(), InvalidArgument,
                      "ImmersedBody", "immersed body distribution index out of range");
        auto &dist = block.distributions[spec.distribution_index];
        // Moment distributions own their state in `moment_storage`; only PDF
        // distributions allocate the `state` adapter, so presence of that
        // adapter is the representation check without branching on the enum.
        const bool is_moment = dist.state == nullptr;
        scheme::IPdfScheme *pdf_engine = nullptr;
        if (!is_moment)
        {
            ASSERT_ENSURE(dist.engine != nullptr, InvalidArgument, "ImmersedBody",
                          "immersed body target distribution has no engine");
            pdf_engine = dynamic_cast<scheme::IPdfScheme *>(dist.engine.get());
            ASSERT_ENSURE(pdf_engine != nullptr, InvalidArgument, "ImmersedBody",
                          "immersed body attachment requires a distribution-space (PDF) target");
            ASSERT_ENSURE(dist.macro_view.has_value(), InvalidArgument, "ImmersedBody",
                          "immersed body target distribution has no macro field");
        }
        else
        {
            ASSERT_ENSURE(lattice_d(dist.lattice_tag) == spec.dimension, InvalidArgument,
                          "ImmersedBody",
                          "immersed body dimension must match the moment lattice dimension");
        }

        constexpr core::real_t kPi = core::real_t(3.14159265358979323846);
        auto cloud = std::make_shared<dynamics::ibm::LagrangianMarkerCloud>();
        const int marker_count = spec.markers > 0 ? spec.markers : (spec.dimension == 3 ? 42 : 16);
        if (spec.dimension == 2)
        {
            const core::real_t weight =
                core::real_t(2) * kPi * spec.radius / static_cast<core::real_t>(marker_count);
            for (int i = 0; i < marker_count; ++i)
            {
                const core::real_t theta = core::real_t(2) * kPi * static_cast<core::real_t>(i) /
                                           static_cast<core::real_t>(marker_count);
                dynamics::ibm::LagrangianMarker marker;
                marker.reference_offset = {spec.radius * std::cos(theta),
                                           spec.radius * std::sin(theta), core::real_t(0)};
                marker.volume_weight = weight;
                cloud->add_marker(marker);
            }
        }
        else
        {
            // Fibonacci sphere: near-uniform marker spacing, area weight per marker.
            const core::real_t weight = core::real_t(4) * kPi * spec.radius * spec.radius /
                                        static_cast<core::real_t>(marker_count);
            const core::real_t golden = kPi * (core::real_t(3) - std::sqrt(core::real_t(5)));
            for (int i = 0; i < marker_count; ++i)
            {
                const core::real_t y =
                    core::real_t(1) - core::real_t(2) *
                                          (static_cast<core::real_t>(i) + core::real_t(0.5)) /
                                          static_cast<core::real_t>(marker_count);
                const core::real_t ring =
                    std::sqrt(std::max(core::real_t(0), core::real_t(1) - y * y));
                const core::real_t theta = golden * static_cast<core::real_t>(i);
                dynamics::ibm::LagrangianMarker marker;
                marker.reference_offset = {spec.radius * ring * std::cos(theta), spec.radius * y,
                                           spec.radius * ring * std::sin(theta)};
                marker.volume_weight = weight;
                cloud->add_marker(marker);
            }
        }
        cloud->update_rigid_body(spec.center, spec.linear_velocity, spec.angular_velocity);

        std::shared_ptr<dynamics::ibm::IbmSweep> sweep;
#ifdef OPENCAL_ENABLE_CUDA
        if (!is_moment && !assembly_->device_assemblies.empty())
        {
            // GPU path: bind the device macro/force buffers and launch the
            // device MDF kernel on the compute stream.  A distribution compiled
            // without a force field gets a device force buffer allocated here;
            // the collision launcher reads it through the runtime slot.
            auto &dev = assembly_->device_assemblies.front();
            std::size_t flat = 0;
            for (std::size_t b = 0; b < spec.block_index; ++b)
                flat += assembly_->blocks[b].distributions.size();
            flat += spec.distribution_index;
            ASSERT_ENSURE(flat < dev.distributions.size(), InvalidArgument, "ImmersedBody",
                          "device distribution index out of range");
            auto &dd = dev.distributions[flat];
            const core::Index stride = dd.macro_storage.num_nodes();
            ASSERT_ENSURE(stride > 0, InvalidArgument, "ImmersedBody",
                          "device macro storage is empty");
            if (!dist.device_force_storage)
            {
                dist.device_force_storage =
                    std::make_shared<backend::DeviceFieldStorage>(stride, 3);
                dist.device_force_pre_populated = std::make_shared<bool>(true);
            }
            sweep = std::make_shared<dynamics::ibm::IbmSweep>(
                cloud, spec.dimension, block.nx, block.ny, block.nz, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, spec.dt, spec.iterations);

            core::real_t *d_macro = dd.macro_storage.data();
            core::real_t *d_force = dist.device_force_storage->data();
            cudaStream_t stream = dev.compute_stream;
            const std::size_t marker_bytes =
                static_cast<std::size_t>(marker_count) * sizeof(backend::DeviceIbmMarker);
            backend::DeviceIbmMarker *raw_markers = nullptr;
            ASSERT_ENSURE(cudaMalloc(reinterpret_cast<void **>(&raw_markers), marker_bytes) ==
                              cudaSuccess,
                          MemoryAllocationFailed, "ImmersedBody",
                          "cudaMalloc failed for immersed body markers");
            std::shared_ptr<backend::DeviceIbmMarker> device_markers(raw_markers,
                                                                     [](backend::DeviceIbmMarker *p)
                                                                     {
                                                                         if (p)
                                                                             cudaFree(p);
                                                                     });
            const int dim = spec.dimension;
            const core::Index nx = block.nx;
            const core::Index ny = block.ny;
            const core::Index nz = block.nz;
            const core::real_t dt = spec.dt;
            const int iterations = spec.iterations;
            sweep->set_gpu_dispatch(
                [device_markers, marker_bytes, marker_count, dim, nx, ny, nz, stride, dt,
                 iterations, d_macro, d_force, stream](
                    dynamics::ibm::LagrangianMarkerCloud &target, const domain::DynamicCellMask *,
                    const domain::CellTransitionReport *, const core::StepContext &)
                {
                    std::vector<backend::DeviceIbmMarker> host_markers(
                        static_cast<std::size_t>(marker_count));
                    auto &markers = target.markers();
                    for (int i = 0; i < marker_count; ++i)
                    {
                        const auto &m = markers[static_cast<std::size_t>(i)];
                        auto &hm = host_markers[static_cast<std::size_t>(i)];
                        for (int d = 0; d < 3; ++d)
                        {
                            hm.pos[d] = m.position[d];
                            hm.target_vel[d] = m.target_velocity[d];
                            hm.force[d] = core::real_t(0);
                        }
                        hm.volume_weight = m.volume_weight;
                    }
                    cudaMemcpyAsync(device_markers.get(), host_markers.data(), marker_bytes,
                                    cudaMemcpyHostToDevice, stream);
                    // The sweep owns the force field for this step: clear the
                    // previous step's accumulated force before spreading.
                    cudaMemsetAsync(d_force, 0,
                                    static_cast<std::size_t>(stride) * 3 * sizeof(core::real_t),
                                    stream);
                    backend::launch_gpu_ibm_multi_direct_forcing(device_markers.get(), marker_count,
                                                                 dim, nx, ny, nz, stride, d_macro,
                                                                 d_force, dt, iterations, stream);
                    cudaMemcpyAsync(host_markers.data(), device_markers.get(), marker_bytes,
                                    cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);
                    for (int i = 0; i < marker_count; ++i)
                    {
                        auto &m = markers[static_cast<std::size_t>(i)];
                        const auto &hm = host_markers[static_cast<std::size_t>(i)];
                        for (int d = 0; d < 3; ++d)
                            m.force[d] = hm.force[d];
                    }
                });
        }
        else
#endif
            if (is_moment)
        {
            // Moment path: the macro state is double-buffered, so the sweep
            // resolves the current layer's rho/u each step through a resolver;
            // the per-node force field is written in PreCollision and read by
            // both the host kernel and the device engine on every collide pass.
            if (!dist.force_view)
            {
                const core::Index num_nodes = block.nx * block.ny * block.nz;
                dist.force_storage = std::make_shared<domain::FieldStorage>(num_nodes, 3);
                dist.force_view.emplace(*dist.force_storage, block.nx, block.ny, block.nz,
                                        block.per_x, block.per_y, block.per_z);
                dist.has_force_field = true;
            }
            auto *force_host = dynamic_cast<IForceFieldHost *>(assembly_->scheme.get());
            ASSERT_ENSURE(force_host != nullptr, InvalidArgument, "ImmersedBody",
                          "the compiled moment scheme does not accept a per-node force field");
            ASSERT_ENSURE(
                force_host->bind_force_field(static_cast<int>(spec.block_index), *dist.force_view),
                InvalidArgument, "ImmersedBody",
                "the moment backend does not support a per-node force field");
            auto &force = *dist.force_view;
            sweep = std::make_shared<dynamics::ibm::IbmSweep>(
                cloud, spec.dimension, block.nx, block.ny, block.nz, nullptr, nullptr, nullptr,
                nullptr, force.fx_data(), force.fy_data(), force.fz_data(), spec.dt,
                spec.iterations);
            const core::Index expected_nodes = block.nx * block.ny * block.nz;
            auto *sync_scheme = assembly_->scheme.get();
            auto sync_host = [sync_scheme]()
            {
                if (sync_scheme != nullptr)
                    sync_scheme->sync_host_state();
            };
            if (spec.dimension == 2)
                sweep->set_macro_pointer_resolver(
                    make_moment_macro_resolver<2>(dist, expected_nodes, sync_host));
            else
                sweep->set_macro_pointer_resolver(
                    make_moment_macro_resolver<3>(dist, expected_nodes, sync_host));
        }
        else
        {
            // CPU PDF path: a body-force sweep needs a force field.  Models without
            // one (e.g. a plain IsothermalFlow) get a lazily allocated field
            // here; the scheme clears it at the start of every step and the
            // collision operator reads it through the same ForceView.
            if (!dist.force_view)
            {
                const core::Index num_nodes = block.nx * block.ny * block.nz;
                dist.force_storage = std::make_shared<domain::FieldStorage>(num_nodes, 3);
                dist.force_view.emplace(*dist.force_storage, block.nx, block.ny, block.nz,
                                        block.per_x, block.per_y, block.per_z);
                dist.has_force_field = true;
            }
            pdf_engine->set_force_field(&dist.force_view.value());
            if (auto *pdf = dynamic_cast<scheme::PdfScheme *>(assembly_->scheme.get()))
                pdf->add_force_field(*dist.force_view);

            auto &macro = *dist.macro_view;
            auto &force = *dist.force_view;
            sweep = std::make_shared<dynamics::ibm::IbmSweep>(
                cloud, spec.dimension, block.nx, block.ny, block.nz, macro.rho_data(),
                macro.ux_data(), macro.uy_data(), macro.uz_data(), force.fx_data(), force.fy_data(),
                force.fz_data(), spec.dt, spec.iterations);
        }

        const dynamics::ibm::RigidBodyKinematics kinematics{spec.center, spec.linear_velocity,
                                                            spec.angular_velocity};
        sweep->set_kinematics([kinematics](std::uint64_t) { return kinematics; });
        sweep->set_body_center(spec.center);

        auto *host = dynamic_cast<ISweepHost *>(assembly_->scheme.get());
        ASSERT_ENSURE(host != nullptr, InvalidArgument, "ImmersedBody",
                      "the compiled scheme does not accept phase sweeps");
        ASSERT_ENSURE(host->add_sweep(SweepPhase::PreCollision, sweep, "ibm"), InvalidArgument,
                      "ImmersedBody", "the scheme rejected the immersed body sweep");
        OPENCAL_INFO("Immersed body attached: ", marker_count, " markers, radius=", spec.radius,
                     ", block=", spec.block_index, ", distribution=", spec.distribution_index);
        return sweep;
    }

    void Simulation::enable_auto_regrid(pipeline::AutoRegridConfig config,
                                        pipeline::AutoRegridDriver::MarkerFn marker,
                                        pipeline::AutoRegridDriver::WeightFn weight,
                                        pipeline::AutoRegridDriver::RebuildFn rebuild)
    {
        int rank_count = 1;
        int my_rank = 0;
        if (communication::MpiGuard::instance().enabled())
        {
            rank_count = communication::MpiGuard::instance().size();
            my_rank = communication::MpiGuard::instance().rank();
        }
        auto_regrid_ = std::make_shared<pipeline::AutoRegridDriver>(
            config, std::move(marker), std::move(weight), std::move(rebuild), rank_count, my_rank,
            pipeline::AutoRegridDriver::SendFn{}, pipeline::AutoRegridDriver::RecvFn{});
    }

    void Simulation::compile()
    {
        // The assembly is heap-owned so its address is stable for the whole
        // run: MpiHaloExchange and API observers keep raw references to it,
        // and moving the Simulation must not invalidate them.
        assembly_ = std::make_shared<SimulationAssembly>();

        // 队列必须在装配之前就位：观察器在 configure 阶段就拿到它，之后每一步
        // 的写盘都走同一条通道，运行结束时只需 drain 一次。
        assembly_->io_queue = std::make_shared<io::AsyncExportQueue>(config_.io_threads);

        const std::string model_name =
            paramweave::get_or_default<paramweave::PhysicsModelKey>(config_.root);
        auto model = create_model(model_name, config_.root);
        ASSERT_ENSURE(model != nullptr, ConfigValidationFailed, "Physics.Model",
                      "Unknown model: " + model_name);
        OPENCAL_INFO("Physics model: ", model->name());

        compile_case(config_, *model, *assembly_, output_dir_);
    }

    void Simulation::report(core::Index num_nodes, core::Index steps, RunStatus status) const
    {
        double wall_s = timer_.elapsed_seconds();
        double mlups = (wall_s > 0.0) ? static_cast<double>(num_nodes) *
                                            static_cast<double>(steps) * 1e-6 / wall_s
                                      : 0.0;

        // The prefix up to "steps: <n>" is parsed by tools/verify.py for the
        // throughput gate; the trailing status is what the operator sees when
        // a run did not complete normally.
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << wall_s << "s"
            << ", MLUPS: " << std::setprecision(1) << mlups
            << ", steps: " << static_cast<long long>(steps) << ", status: " << to_string(status);

        OPENCAL_INFO("=== Simulation finished: ", oss.str(), " ===");
    }

    namespace
    {
        /// 步进中的本地异常在多 rank 作业里必须让整个作业以非零码退出：其余
        /// rank 会停在下一个集合通信（观测归约、halo 交换、稳定性判定）上直到
        /// 超时。单 rank 时不动，交回调用方按普通异常处理。
        void abort_parallel_job(const std::string &case_name, const char *what)
        {
            if (communication::MpiGuard::instance().size() <= 1)
                return;
            OPENCAL_ERROR("Simulation '", case_name, "': ", what,
                          "; aborting the job so the other ranks do not block in a collective");
            communication::global_abort(1);
        }
    } // namespace

    bool Simulation::step()
    {
        if (!assembly_ || !assembly_->scheme)
        {
            status_ = RunStatus::InvalidInput;
            return false;
        }
        // Once a terminal state is recorded, a staged driver must not restart
        // the loop: the verdict is final and repeated calls report no progress.
        if (status_.has_value())
            return false;

        if (cancel_requested_)
        {
            status_ = RunStatus::Cancelled;
            return false;
        }

        auto &sim = *assembly_;
        const core::Index before = sim.driver->current_step();
        pipeline::StepOutcome outcome{};
        try
        {
            outcome = sim.driver->execute_step(*sim.scheme);
        }
        catch (const std::exception &error)
        {
            // Classify before rethrowing so status() still names the failure
            // if the caller catches the exception and inspects the run.
            status_ = classify_exception(error);
            abort_parallel_job(config_.name, error.what());
            throw;
        }
        catch (...)
        {
            status_ = RunStatus::InvalidInput;
            abort_parallel_job(config_.name, "unknown exception while stepping");
            throw;
        }

        // The driver is the only source of a terminal state: a stop condition
        // (Converged/Diverged) or a refused commit (StepRejected).
        if (outcome.terminal())
        {
            status_ =
                outcome.status != RunStatus::Completed ? outcome.status : RunStatus::StepRejected;
            return false;
        }
        if (sim.driver->current_step() <= before)
        {
            // No committed progress without a driver verdict still ends the
            // staged run instead of spinning on the same step forever.
            status_ = RunStatus::StepRejected;
            return false;
        }
        if (auto_regrid_ && auto_regrid_->enabled())
            auto_regrid_->tick(sim.driver->current_step());
        return true;
    }

    RunStatus Simulation::run_to(core::Index target_step)
    {
        if (status_.has_value())
            return *status_;
        if (!assembly_ || !assembly_->driver || !assembly_->scheme)
        {
            status_ = RunStatus::InvalidInput;
            return *status_;
        }

        auto &sim = *assembly_;
        while (sim.driver->current_step() < target_step)
        {
            if (!step())
                return status_.value_or(RunStatus::StepRejected);
        }
        return RunStatus::Completed;
    }

    bool Simulation::save_checkpoint()
    {
        if (!assembly_ || !assembly_->driver)
        {
            status_ = RunStatus::InvalidInput;
            return false;
        }
        auto &sim = *assembly_;
        // A pending cross-rank stability failure must be reduced before the
        // snapshot is taken: a manual save on a step without a scheduled
        // observer would otherwise persist a state the run itself rejects.
        for (const auto &scheme : {sim.scheme, sim.auxiliary_scheme})
        {
            if (!scheme || scheme->flush_pending_stability())
                continue;
            // A failed reduction means the reduced stability mask was non-zero:
            // that is a numerical divergence, not a rejected input.
            const RunStatus pending = RunStatus::Diverged;
            if (!status_.has_value())
                status_ = pending;
            OPENCAL_ERROR("Simulation '", config_.name,
                          "': refusing to save a checkpoint after a pending stability failure (",
                          to_string(pending), ")");
            return false;
        }
        return pipeline::save_checkpoint(*assembly_, assembly_->driver->current_step(),
                                         assembly_->driver->current_parity(), config_.checkpoint,
                                         output_dir_);
    }

    bool Simulation::restore_checkpoint()
    {
        if (!assembly_)
        {
            status_ = RunStatus::InvalidInput;
            return false;
        }
        pipeline::CheckpointSummary summary;
        if (!pipeline::restore_checkpoint(*assembly_, config_.checkpoint, output_dir_, summary))
            return false;
        pipeline::publish_restored_state(*assembly_, summary);
        return true;
    }

    Simulation::~Simulation()
    {
        // 分段驱动（step()/run_to()）不一定调用 run()，这里兜底收尾，保证
        // 累计型观察器仍然产出文件；析构不允许抛异常。
        try
        {
            finalize();
        }
        catch (...)
        {
        }
    }

    bool Simulation::finalize()
    {
        if (finalized_)
            return finalize_ok_;
        finalized_ = true;
        finalize_ok_ = true;
        if (!assembly_)
        {
            communication::global_barrier();
            return true;
        }

        auto &sim = *assembly_;

        // 退出顺序是固定的：观察器收尾 → 排空 IO 队列 → 依赖目录列举的断点
        // 清理 → 显式 MPI barrier。提前任何一步都会让后续动作看到半成品（例如
        // 清理删掉仍在写的快照），或让收尾输出丢失。
        // barrier 必须放在收尾末尾：各 rank 的收尾与集合通信时长不同，先完成的
        // rank 若直接析构 MpiEnvironment 触发 MPI_Finalize，其他 rank 仍在写盘
        // 或做集合通信时会失败；它也必须晚于 drain，确保队列线程不再触碰任何
        // 与 MPI 相关的状态。
        //
        // 结果位只在所有步骤都走完之后才置真：中途抛异常必须留下 false，
        // 否则后续调用（含析构兜底）会静默返回「收尾成功」，而排空从未发生。
        try
        {
            // A deferred cross-rank stability reduction has to happen before
            // the run publishes its final outputs or exits: a failure found on
            // a non-check step would otherwise never reach the manifest or the
            // exit code.  The call is collective, so every rank reaches it at
            // the same point in finalize().
            auto flush_scheme = [&](const std::shared_ptr<core::IStepScheme> &scheme)
            {
                if (!scheme || scheme->flush_pending_stability())
                    return;
                // A failed reduction means the reduced stability mask was
                // non-zero: report divergence, not a generic rejected step.
                const RunStatus pending = RunStatus::Diverged;
                if (!status_.has_value())
                    status_ = pending;
                OPENCAL_ERROR("Simulation '", config_.name,
                              "': a pending stability failure was reduced during finalize (",
                              to_string(pending), ")");
                finalize_ok_ = false;
            };
            flush_scheme(sim.scheme);
            flush_scheme(sim.auxiliary_scheme);

            observers::write_run_manifest(sim, output_dir_, "field", &config_,
                                          to_string(status_.value_or(RunStatus::Completed)));
            if (sim.driver)
                for (const auto &observer : sim.driver->observers())
                    observer->finalize();
        }
        catch (const std::exception &e)
        {
            OPENCAL_ERROR("Simulation '", config_.name,
                          "': observer finalization failed: ", e.what());
            if (!status_.has_value())
                status_ = classify_exception(e);
            finalize_ok_ = false;
        }
        catch (...)
        {
            OPENCAL_ERROR("Simulation '", config_.name,
                          "': observer finalization failed with an unknown "
                          "exception");
            if (!status_.has_value())
                status_ = RunStatus::InvalidInput;
            finalize_ok_ = false;
        }

        // 排空必须无条件执行：已入队的任务要么落盘、要么被队列报成失败，
        // 不能因为收尾阶段出过异常就把它们留在队列里。没有绑定执行器时
        // sink 的 drain 是空操作。
        const bool drained = sim.export_sink().drain();
        finalize_ok_ = finalize_ok_ && drained;
        if (!drained && !status_.has_value())
            status_ = RunStatus::IoError;

        if (finalize_ok_ && config_.checkpoint.enabled)
            pipeline::cleanup_checkpoints(config_.checkpoint, output_dir_);

        // 无论 finalize_ok_ 真假都要到达这里：失败的 rank 也必须参与 barrier，
        // 否则其他 rank 会永远等待，MPI_Finalize 也可能在未同步的状态下发生。
        communication::global_barrier();
        return finalize_ok_;
    }

    RunStatus Simulation::run()
    {
        if (!assembly_ || !assembly_->scheme || !assembly_->driver)
        {
            status_ = RunStatus::InvalidInput;
            return *status_;
        }

        auto &sim = *assembly_;
        const core::Index max_steps = static_cast<core::Index>(config_.max_steps);

        OPENCAL_INFO("Starting main loop: ", static_cast<long long>(max_steps), " steps");

        RunStatus result = RunStatus::Completed;
        try
        {
            result = run_to(max_steps);
        }
        catch (const std::exception &error)
        {
            result = status_.has_value() ? *status_ : classify_exception(error);
            status_ = result;
            OPENCAL_ERROR("Simulation '", config_.name, "': step failed: ", error.what());
        }
        catch (...)
        {
            result = status_.has_value() ? *status_ : RunStatus::InvalidInput;
            status_ = result;
            OPENCAL_ERROR("Simulation '", config_.name, "': step failed with an unknown exception");
        }

        // Finalize unconditionally: queued outputs must be drained and the
        // manifest written even when the run failed, so the output set names
        // the terminal state instead of looking like a normal completion.
        const bool io_ok = finalize();
        if (status_.has_value())
            result = *status_;
        else if (!io_ok)
        {
            status_ = RunStatus::IoError;
            result = RunStatus::IoError;
        }
        else
            status_ = result;

        core::Index fluid_nodes = 0;
        for (const auto &blk : sim.blocks)
            fluid_nodes += blk.index_lists ? blk.index_lists->fluid().size() : 0;
        this->report(fluid_nodes > 0 ? fluid_nodes : config_.grid.num_nodes(),
                     sim.driver->current_step(), result);
        OPENCAL_INFO("Simulation '", config_.name, "' finished at step ",
                     static_cast<long long>(sim.driver->current_step()), " with status ",
                     to_string(result));

        return result;
    }

} // namespace opencal
