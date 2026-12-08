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

#include "../compile_context.hpp"

namespace opencal {
namespace {
// Helper for std::visit pattern matching
template<class... Ts> struct overloaded : Ts... { using Ts::operator()...; };
template<class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

static void compile_pdf_force_fields(CompileContext& ctx);
static void compile_classify_and_build(CompileContext& ctx);
static void compile_gpu_setup(CompileContext& ctx);
static void compile_collision_sweeps(CompileContext& ctx);
static void compile_boundaries(CompileContext& ctx);
static void compile_observers(
    CompileContext& ctx,
    std::vector<std::shared_ptr<core::IObserver>>& observers);
static void compile_convergence(
    CompileContext& ctx,
    std::vector<std::shared_ptr<core::IObserver>>& observers);
static void compile_mpi_halo(CompileContext& ctx);
static void compile_diagnostics(const CompileContext& ctx);

pipeline::SchemeBuildResult assemble_pdf_scheme(CompileContext& ctx)
{
    auto& sim = ctx.sim;
    sim.capabilities = {core::RepresentationKind::Pdf, ctx.use_mpi,
                        ctx.spec.execution.backend == Backend::Cuda};

    auto pdf = std::make_shared<scheme::PdfScheme>(
        sim.driver->perf_registry());
    sim.scheme = pdf;

    pdf->set_mpi_enabled(ctx.use_mpi);
    pdf->set_stability_check_interval(
        static_cast<core::Index>(ctx.spec.execution.stability_check_interval));
    compile_pdf_force_fields(ctx);
    compile_classify_and_build(ctx);  // Must run after storage_and_init:
                                     // needs sim.distributions for build_inner_outer
    compile_collision_sweeps(ctx);   // Must run before compile_gpu_setup:
                                     // GPU sweeps need d.engine != nullptr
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

    pipeline::SchemeBuildResult result;
    result.scheme = pdf;
    compile_observers(ctx, result.observers);
    compile_convergence(ctx, result.observers);
    compile_mpi_halo(ctx);
    compile_diagnostics(ctx);
    return result;
}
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
                    as_pdf_scheme(sim)->add_post_collision_sweep(std::move(sweep));
                });
            }
        }
    }
#endif
}

// ═══ 5. Assembly base ═══ (was after GridClassifier; now before — no dependency on it)

static void compile_pdf_force_fields(CompileContext& ctx)
{
    auto& sim = ctx.sim;

    // ── Register force fields with scheduler ──
    for (auto& d : sim.distributions) {
        if (d.has_force_field && d.force_view)
            as_pdf_scheme(sim)->add_force_field(*d.force_view);
    }
}

// ═══ 8. GPU setup (gather offsets + collision sweeps) ═══

#ifdef OPENCAL_ENABLE_CUDA

/// Body force advertised by the distribution's PDF scheme (zero otherwise).
static core::Vector<core::real_t, 3>
scheme_body_force(const SimulationAssembly::Distribution& d)
{
    if (auto* pdf = dynamic_cast<const opencal::scheme::IPdfScheme*>(d.engine.get()))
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
            if (!d.engine) continue;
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
            gpu_sweep->set_scheme(d.engine);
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
                as_pdf_scheme(sim)->add_inner_collision(gpu_sweep, "gpu_collision");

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

    auto make_sweep = [&](core::IPdfEngine &step, auto span) -> std::shared_ptr<core::ISweep>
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
        if (!d.engine)
        {
            if (!d.scalar_views.empty())
            {
                auto &fluid_macro = *sim.distributions[0].macro_view;
                auto &scalar = d.scalar_views.begin()->second;
                d.engine = dynamics::create_scalar_scheme(
                    d.lattice_tag, d.collision_type,
                    d.pdf_view_any(), scalar,
                    d.macro_view ? &*d.macro_view : nullptr,
                    fluid_macro, d.omega());
                if (auto* pdf = dynamic_cast<scheme::IPdfScheme*>(d.engine.get())) {
                    if (d.has_force_field && d.force_view)
                        pdf->set_force_field(&d.force_view.value());
                    pdf->set_channels(&d.channels);
                }
            }
            else if (d.has_macro_fields)
            {
                d.engine = dynamics::create_fluid_scheme(
                    d.lattice_tag, d.collision_type,
                    d.pdf_view_any(), *d.macro_view, d.omega());
                if (auto* pdf = dynamic_cast<scheme::IPdfScheme*>(d.engine.get()))
                {
                    if (d.has_force_field && d.force_view)
                        pdf->set_force_field(&d.force_view.value());
                    // Connect ChannelStorage (for ZCS m^(φC)/∇ρ, scalar advection, etc.)
                    pdf->set_channels(&d.channels);
                }
            }
        }

        // Configure the collision operator from YAML (body force, SGS constants).
        if (auto* pdf = dynamic_cast<scheme::IPdfScheme*>(d.engine.get()))
            pdf->configure(ctx.model.physics_config());

        if (!d.engine)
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
                as_pdf_scheme(sim)->add_inner_collision(make_sweep(*d.engine, inner));
                as_pdf_scheme(sim)->add_outer_collision(make_sweep(*d.engine, outer)); });
            }
            else if (!fluid_all.empty())
            {
                dispatch_by_lattice(d.lattice_tag, [&](auto lat)
                                    { as_pdf_scheme(sim)->add_inner_collision(make_sweep(*d.engine, fluid_all)); });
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
                                    { as_pdf_scheme(sim)->add_outer_collision(make_sweep(*d.engine, outer)); });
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
                        as_pdf_scheme(sim)->add_boundary_sweep(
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
                as_pdf_scheme(sim)->add_boundary_sweep(
                    std::make_shared<pipeline::BoundarySweep>(std::move(bc)));
            });
        }
    }

#ifdef OPENCAL_ENABLE_CUDA
    // Register GPU boundary sweeps to Scheduler Phase B1
    int gpu_boundary_total = 0;
    for (auto& gbs : ctx.gpu_boundary_sweeps) {
        if (gbs && gbs->count() > 0) {
            as_pdf_scheme(sim)->add_boundary_sweep(gbs, "gpu_boundary");
            gpu_boundary_total += static_cast<int>(gbs->count());
        }
    }
    OPENCAL_TRACE("GPU boundaries registered: sweeps=", ctx.gpu_boundary_sweeps.size(),
                  " total_boundary_ops=", gpu_boundary_total);
#endif
}

// ═══ 11. Observers ═══

static void compile_observers(
    CompileContext& ctx,
    std::vector<std::shared_ptr<core::IObserver>>& observers)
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
            obs->set_interval(interval);
            observers.push_back(std::move(obs));
        } else {
            OPENCAL_WARN("Observer type '", obs_spec.type,
                         "' not found in core::Registry — observer will NOT run. "
                         "Check that the observer is registered before compile().");
        }
    }
}

// ═══ 12. Convergence ═══

static void compile_convergence(
    CompileContext& ctx,
    std::vector<std::shared_ptr<core::IObserver>>& observers)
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
        obs->set_interval(interval);
        observers.push_back(std::move(obs));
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

        as_pdf_scheme(ctx.sim)->set_halo_exchange(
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

namespace pipeline {

SchemeBuildResult build_pdf_scheme(SchemeBuildContext& ctx)
{
    auto* state = ctx.compile;
    ASSERT_ENSURE(state != nullptr, InvalidArgument, "SchemeBuildContext",
                  "PDF builder requires the in-flight compile context");
    return assemble_pdf_scheme(*state);
}

} // namespace pipeline

} // namespace opencal
