#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>
#include <OpenCAL/pipeline/observation.hpp>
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
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/decomposition/greedy_balancer.hpp>
#include <OpenCAL/decomposition/load_balancer.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/local_domain.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/observers/statistics_convergence_monitor.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/model_boundary_builder.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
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
#include <OpenCAL/backend/cuda_device_buffer.hpp>
#include <OpenCAL/communication/gpu_halo_codec.hpp>
#endif

#include "../compile_context.hpp"
#include "../convergence_builder.hpp"

#include <utility>

namespace opencal {
namespace {
// Helper for std::visit pattern matching
template<class... Ts> struct overloaded : Ts... { using Ts::operator()...; };
template<class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

static void compile_pdf_force_fields(CompileContext& ctx,
                                     scheme::PdfScheme& pdf);
static void compile_classify_and_build(CompileContext& ctx);
static void compile_gpu_setup(CompileContext& ctx);
static void compile_collision_sweeps(CompileContext& ctx);
static void compile_boundaries(CompileContext& ctx);
static void compile_convergence(
    CompileContext& ctx,
    pipeline::Observation& observations);
static void compile_mpi_halo(CompileContext& ctx, scheme::PdfScheme& pdf);
static void compile_diagnostics(const CompileContext& ctx);

/// Register a sweep through the scheme's assembly surface and fail loudly when
/// the scheme does not support the requested phase.
static void register_sweep(CompileContext& ctx, SweepPhase phase,
                           std::shared_ptr<core::ISweep> sweep,
                           std::string label = "")
{
    if (ctx.sweep_host &&
        ctx.sweep_host->add_sweep(phase, std::move(sweep), std::move(label)))
        return;
    OPENCAL_ERROR("compile: scheme rejected sweep registration (phase ",
                  static_cast<int>(phase), ")");
    ASSERT_ENSURE(false, ConfigValidationFailed, "SweepAssembly",
                  "scheme rejected sweep registration");
}

std::shared_ptr<core::IStepScheme> assemble_pdf_scheme(
    CompileContext& ctx, pipeline::Observation& observations)
{
    auto& sim = ctx.sim;

    auto pdf = std::make_shared<scheme::PdfScheme>(
        sim.driver->perf_registry());
    sim.scheme = pdf;
    ctx.sweep_host = pdf.get();

    pdf->set_mpi_enabled(ctx.use_mpi);
    pdf->set_stability_check_interval(
        static_cast<core::Index>(ctx.spec.stability_check_interval));
    compile_pdf_force_fields(ctx, *pdf);
    compile_classify_and_build(ctx);  // Must run after storage_and_init:
                                     // needs sim.distributions for build_inner_outer
    compile_collision_sweeps(ctx);   // Must run before compile_gpu_setup:
                                     // GPU sweeps need d.engine != nullptr
    // 模型的冷路径配置也按块进行：通道、标志场指针都是块内的对象。
    for (auto& blk : sim.blocks)
        ctx.model.configure_schemes(blk, blk.model_blocks);
    apply_interactions(sim, *ctx.sweep_host, ctx.model.coupling_specs());
    compile_gpu_setup(ctx);

    // Mixture velocity (lazy — only when >= 2 fluid distributions), per block
    for (auto& blk : sim.blocks)
    {
        if (blk.fluid_count() >= 2)
        {
            blk.mixture_velocity_storage =
                std::make_shared<domain::FieldStorage>(blk.num_nodes(), 4);
            blk.mixture_velocity.emplace(
                *blk.mixture_velocity_storage,
                blk.nx, blk.ny, blk.nz,
                blk.per_x, blk.per_y, blk.per_z);
        }
    }

    compile_boundaries(ctx);
    // Model-declared scalar boundaries are typed values; this builder owns
    // their construction and installs them in the post-collision stage.
    for (auto& blk : sim.blocks)
        pipeline::ModelBoundaryBuilder(blk, *ctx.sweep_host)
            .add_all(ctx.model.scalar_boundaries());

    observations.compile(ctx.spec, ctx.root, sim, *ctx.prep, ctx.output_dir);
    compile_convergence(ctx, observations);
    compile_mpi_halo(ctx, *pdf);
    compile_diagnostics(ctx);
    return pdf;
}
static void compile_classify_and_build(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;

    // 分类、内外点切分与索引表都是块内的量：每块各自算一次。
    for (std::size_t bi = 0; bi < sim.blocks.size(); ++bi)
    {
        ctx.select_block(bi);
        auto& blk = ctx.block();
        OPENCAL_INFO("GridClassifier: classifying ", blk.num_nodes(),
                     " nodes of block ", static_cast<long long>(blk.block_id()),
                     "...");

    // ── Stage 1: classify every allocated node ──
    // BlockDomain is the single source of truth for local dimensions, halos,
    // offsets, and per_* — no separate GridSpec or MpiBlockInfo needed.
    domain::BlockDomain classify_block = blk.domain();
    // Non-MPI block needs periodicity set from global config
    if (!blk.distributed) {
        classify_block.set_periodicity(ctx.global_domain.per_x,
                                       ctx.global_domain.per_y,
                                       ctx.global_domain.per_z);
    }
    auto classify_result = domain::GridClassifier::classify_points(
        classify_block, *blk.flag_field, ctx.global_domain);

    // Stage 2: split FLUID nodes into inner / outer
    if (!blk.distributions.empty()) {
        dispatch_by_lattice(blk.distributions[0].lattice_tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            // 内存坐标是本地块（含 halo）的布局，不是全局网格。
            domain::GridClassifier::build_inner_outer<L>(
                classify_result, blk.nx, blk.ny, blk.nz);
        });
    }

    // ── Transfer results to the block ──
    blk.flag_field = std::make_shared<domain::FlagField>(
        std::move(classify_result.flag_field));
    blk.index_lists = std::make_shared<domain::IndexLists>(
        std::move(classify_result.index_lists));
    }
    ctx.select_block(0);

    // 物理面包络不需要、也不能被填充：它没有发送方，唯一正确的用法是在碰撞
    // 拉取时按壁面闭合处理。曾经用“从相邻流体单元抄一份”的启发式填充补齐它，
    // 但那条规则与单 rank 的数组边界反弹在边/角上不等价，于是同一个算例在
    // 1 rank 与 2 rank 下走两套离散。
}

// ═══ 5. Assembly base ═══ (was after GridClassifier; now before — no dependency on it)

static void compile_pdf_force_fields(CompileContext& ctx,
                                     scheme::PdfScheme& pdf)
{
    // ── Register the force fields of every local block ──
    for (auto& blk : ctx.sim.blocks)
        for (auto& d : blk.distributions)
            if (d.has_force_field && d.force_view)
                pdf.add_force_field(*d.force_view);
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
    const Config& s)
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
        hp.omega_bulk = opencal::dynamics::rules::cumulant::omega_bulk;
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
    const Config& s,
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
        hp.omega_bulk = opencal::dynamics::rules::cumulant::omega_bulk;
        hp.omega_3    = core::real_t(1.0);
        hp.omega_4    = core::real_t(1.0);
        cudaMemcpy(d_params, &hp, sizeof(backend::DeviceCumulantParams),
                  cudaMemcpyHostToDevice);
    }  // "Smagorinsky" / "Wale" 已迁移至 combinator — 由 BGK 分支处理 DeviceBgkParams
}


#endif // OPENCAL_ENABLE_CUDA

static void compile_gpu_setup(CompileContext& ctx)
{
#if !defined(OPENCAL_ENABLE_CUDA)
    // 未编译 CUDA 时装配代码整个不存在。显式拒绝而不是安静地跑 CPU：
    // 用户既然写了 Backend: Cuda，物理算例就该按 GPU 的语义执行。
    ASSERT_ENSURE(ctx.spec.backend != BackendKind::Cuda,
                  ConfigValidationFailed, "Execution.Backend",
                  "this build has no CUDA backend; configure with "
                  "-DOPENCAL_ENABLE_CUDA=ON, or use CpuSerial / CpuOmp");
#endif
#ifdef OPENCAL_ENABLE_CUDA
    auto& s = ctx.spec;
    auto& sim = ctx.sim;

    // 采集偏移放在一张 rank 级常量表里：块尺寸不一致时这张表对第二块就是错
    // 的，于是在装配期拒绝，而不是让某些块按错误的偏移拉取邻居。
    if (s.backend >= BackendKind::Cuda && !sim.blocks.empty())
    {
        const auto& first = sim.blocks.front();
        for (const auto& blk : sim.blocks)
            ASSERT_ENSURE(blk.nx == first.nx && blk.ny == first.ny &&
                              blk.nz == first.nz,
                          ConfigValidationFailed, "Execution.Blocks",
                          "the Cuda backend keeps one gather-offset table per rank, "
                          "so all blocks of a rank must have the same dimensions");
    }

    // ── Upload NeighborOffsets to __constant__ memory ──
    if (s.backend >= BackendKind::Cuda)
    {
        cudaError_t init_err = cudaSetDevice(0);
        if (init_err != cudaSuccess) {
            OPENCAL_ERROR("cudaSetDevice(0) before gather-offset upload failed: ",
                          cudaGetErrorString(init_err));
        }
        cudaDeviceSynchronize();

        OPENCAL_INFO("GPU backend detected. Computing gather offsets...");
        if (!sim.blocks.empty() && !sim.blocks.front().distributions.empty())
        {
            const auto& blk = sim.blocks.front();
            dispatch_by_lattice(blk.distributions[0].lattice_tag, [&](auto lat)
            {
                using L = typename decltype(lat)::type;
                domain::NeighborOffsets<L> host_offsets =
                    domain::NeighborOffsets<L>::compute(blk.nx, blk.ny, blk.nz);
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

    // ═══ GPU collision sweeps (BackendKind::Cuda) ═══
    ctx.gpu_boundary_sweeps.clear();
    ctx.gpu_boundary_dispatches.clear();
    ctx.gpu_collision_sweeps.clear();

    if (s.backend == BackendKind::Cuda)
    {
        // 一个 rank 只在一张卡上算它分到的块：区域分解只有 MPI 那一套，GPU 是
        // 这块的计算设备，不是第二个分解维度。想多用几张卡就多开 rank。
        int device_count = 0;
        cudaError_t cnt_err = cudaGetDeviceCount(&device_count);
        ASSERT_ENSURE(cnt_err == cudaSuccess && device_count >= 1,
                      MemoryAllocationFailed, "Execution.Backend",
                      std::string("Backend: Cuda needs a usable device, but none is "
                                  "visible (") + cudaGetErrorString(cnt_err) + ")");

        // rank 与设备取模配对：一台机器上开多个 rank 时各占一张卡；rank 多于
        // 卡数就复用同一张卡，仍然正确，只是要互相争用显存与算力。
        const int rank = communication::MpiGuard::instance().rank();
        const int gpu_id = rank % device_count;
        OPENCAL_INFO_ALL("GPU backend: rank ", rank, " runs on device ", gpu_id,
                         " (of ", device_count, ")");

        using backend::DeviceFieldStorage;
        using backend::DeviceAssembly;

        ctx.gpu_halo_bindings.clear();

        // ── Create the DeviceAssembly ──
        sim.device_assemblies.clear();
        sim.device_assemblies.emplace_back();
        {
            DeviceAssembly& asm_ = sim.device_assemblies.back();
            asm_.gpu_id = gpu_id;
            cudaError_t se = cudaSetDevice(gpu_id);
            ASSERT_ENSURE(se == cudaSuccess, MemoryAllocationFailed,
                          "Execution.Backend",
                          std::string("cudaSetDevice(") + std::to_string(gpu_id) +
                              ") failed: " + cudaGetErrorString(se));
            cudaError_t err = cudaStreamCreate(&asm_.compute_stream);
            ASSERT_ENSURE(err == cudaSuccess, MemoryAllocationFailed,
                          "Execution.Backend",
                          std::string("cudaStreamCreate failed: ") +
                              cudaGetErrorString(err));
        }
        DeviceAssembly& dev = sim.device_assemblies.front();

        // 每块各自上传标志场、建立自己的设备分布副本与扫部；设备组装只有
        // 一个，分布按块顺序追加，索引与布局都由各块自己的尺寸决定。
        for (std::size_t bi = 0; bi < sim.blocks.size(); ++bi)
        {
        ctx.select_block(bi);
        auto& blk = ctx.block();
        auto& idx_lists = *blk.index_lists;

        // Upload flag field to device (RAII via CudaDeviceBuffer)
        std::size_t flag_bytes = static_cast<std::size_t>(blk.num_nodes()) * sizeof(uint8_t);
        backend::CudaDeviceBuffer flag_buf(blk.flag_field->data(), flag_bytes);
        uint8_t* d_flags = static_cast<uint8_t*>(flag_buf.release());
        blk.d_flags_guard = std::shared_ptr<uint8_t>(
            d_flags, [](uint8_t* p) { cudaFree(p); });
        OPENCAL_DEBUG("GPU backend: flag field uploaded (", blk.num_nodes(),
                      " nodes of block ", static_cast<long long>(blk.block_id()), ")");

        // Track per-distribution GPU state
        struct GpuDistState {
            core::real_t* d_pdf   = nullptr;
            core::real_t* d_macro = nullptr;
            core::real_t* d_force = nullptr;
            std::shared_ptr<void>      d_params;
            std::shared_ptr<uint64_t>  d_err_mask;
            std::shared_ptr<core::Index> d_inner_idx;
            std::shared_ptr<core::Index> d_outer_idx;
            const uint8_t* d_flags = nullptr;
        };

        for (int i = 0; i < static_cast<int>(blk.distributions.size()); ++i)
        {
            auto& d = blk.distributions[i];
            if (!d.engine) continue;
            // 分布自己保存碰撞模型名：建 Scheme 与选 GPU 内核必须读同一处，
            // 否则两边可能对同一个 block 用不同的碰撞类型。
            const std::string& collision_type = d.collision_type;

            // 所有碰撞类型现在均通过 combinator 路径支持 GPU
            if (collision_type != "BGK" &&
                collision_type != "TRT" &&
                collision_type != "MRT" &&
                collision_type != "Cumulant" &&
                collision_type != "Regularized" &&
                collision_type != "Smagorinsky" &&
                collision_type != "Wale" &&
                collision_type != "CentralMoment")
            {
                OPENCAL_INFO("GPU: collision type '", collision_type,
                             "' not GPU-accelerated; using CPU for '", d.name, "'");
                continue;
            }

            auto nbytes_pdf   = static_cast<std::size_t>(blk.num_nodes()) *
                                static_cast<std::size_t>(d.pdf_storage()->num_components()) *
                                sizeof(core::real_t);
            auto nbytes_macro = static_cast<std::size_t>(blk.num_nodes()) * 4 * sizeof(core::real_t);

            // ── Create the DeviceDistribution ──
            cudaSetDevice(dev.gpu_id);
            auto d_pdf  = DeviceFieldStorage::from_host(*d.pdf_storage(), dev.gpu_id);
            auto d_macro = DeviceFieldStorage::from_host(*d.macro_storage, dev.gpu_id);
            backend::DeviceDistribution dd(std::move(d_pdf), std::move(d_macro));
            if (d.force_storage) {
                dd.force_storage = DeviceFieldStorage::from_host(*d.force_storage, dev.gpu_id);
            }
            dev.distributions.push_back(std::move(dd));

            // 观测与断点读宿主副本，页锁定内存让 D2H 直接写进去。
            dev.pinned_guards.push_back(
                backend::PinnedMemoryGuard::pin(*d.pdf_storage()));
            dev.pinned_guards.push_back(
                backend::PinnedMemoryGuard::pin(*d.macro_storage));
            if (d.force_storage) {
                dev.pinned_guards.push_back(
                    backend::PinnedMemoryGuard::pin(*d.force_storage));
            }

            // ── Auxiliary device buffers ──
            GpuDistState st;
            {
                OPENCAL_CUDA_CHECK(cudaSetDevice(dev.gpu_id),
                                   "compile/cudaSetDevice for error mask");
                auto& dd = dev.distributions.back();
                st.d_pdf   = dd.pdf_storage.data();
                st.d_macro = dd.macro_storage.data();
                st.d_force = dd.force_storage ? dd.force_storage->data() : nullptr;
                st.d_flags = d_flags;

                // Collision parameters
                st.d_params = make_collision_params_device(collision_type, d, s);

                // Per-device error mask
                uint64_t* d_err_raw = nullptr;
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
                OPENCAL_DEBUG("GPU backend: uploading ", N_inner, " inner node indices to GPU ", dev.gpu_id);
                OPENCAL_CUDA_CHECK(cudaMalloc(&d_indices, N_inner * sizeof(core::Index)),
                                   "compile/cudaMalloc d_indices");
                OPENCAL_CUDA_CHECK(
                    cudaMemcpy(d_indices, inner_nodes.data(),
                               N_inner * sizeof(core::Index), cudaMemcpyHostToDevice),
                    "compile/cudaMemcpy d_indices");
                st.d_inner_idx = std::shared_ptr<core::Index>(
                    d_indices, [](core::Index* p) { cudaFree(p); });

                // Outer node index list — 贴数组边界的流体点，gather 偏移不成立
                auto outer_nodes = idx_lists.outer_nodes();
                core::Index N_outer = static_cast<core::Index>(outer_nodes.size());
                if (N_outer > 0) {
                    core::Index* d_outer = nullptr;
                    OPENCAL_CUDA_CHECK(
                        cudaMalloc(&d_outer, N_outer * sizeof(core::Index)),
                        "compile/cudaMalloc d_outer_idx");
                    OPENCAL_CUDA_CHECK(
                        cudaMemcpy(d_outer, outer_nodes.data(),
                                   N_outer * sizeof(core::Index),
                                   cudaMemcpyHostToDevice),
                        "compile/cudaMemcpy d_outer_idx");
                    st.d_outer_idx = std::shared_ptr<core::Index>(
                        d_outer, [](core::Index* p) { cudaFree(p); });
                }
            }

            // Host-side references
            auto h_pdf   = d.pdf_storage();
            auto h_macro = d.macro_storage;
            auto h_force = d.force_storage;
            auto lattice_tag = d.lattice_tag;
            auto collision   = collision_type;
            std::size_t sz_pdf   = nbytes_pdf;
            std::size_t sz_macro = nbytes_macro;
            core::Index N_total = blk.num_nodes();
            auto inner_nodes = idx_lists.inner_nodes();
            core::Index N_inner = static_cast<core::Index>(inner_nodes.size());

            // ── Build GpuCollisionSweep ──
            auto gpu_sweep = std::make_shared<backend::GpuCollisionSweep>();
            gpu_sweep->set_scheme(d.engine);
            ctx.gpu_collision_sweeps.push_back(gpu_sweep);

            // Param uploader
            {
                auto coll_type = collision_type;
                auto d_params_shared = st.d_params;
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
                bd.d_pdf        = st.d_pdf;
                bd.d_macro      = st.d_macro;
                bd.d_flags_ptr  = st.d_flags;
                bd.N_total      = N_total;
                bd.block        = bi;
                ctx.gpu_boundary_dispatches.push_back(bd);
            }

            // ── Register GPU launchers ──
            std::size_t force_bytes_gpu = 0;
            if (st.d_force)
                force_bytes_gpu = static_cast<std::size_t>(blk.num_nodes()) * 3 * sizeof(core::real_t);

            core::Index N_outer = static_cast<core::Index>(idx_lists.outer_nodes().size());

            // gather 参数：内侧用 __constant__ 偏移，外侧贴数组边界，必须按
            // 坐标回绕（周期轴）或在越界方向做半程反弹，与宿主无偏移路径同义。
            backend::GpuGatherConfig gather_cfg;
            gather_cfg.nx = blk.nx;
            gather_cfg.ny = blk.ny;
            gather_cfg.nz = blk.nz;
            gather_cfg.per_x = blk.per_x ? 1 : 0;
            gather_cfg.per_y = blk.per_y ? 1 : 0;
            gather_cfg.per_z = blk.per_z ? 1 : 0;
            gather_cfg.mode = backend::GpuGatherConfig::Offsets;
            auto gather_outer_cfg = gather_cfg;
            gather_outer_cfg.mode = backend::GpuGatherConfig::BoundsChecked;
            // 物理面包络的设备标志：外侧点拉取它时必须按壁面闭合，和宿主路径
            // 用同一份判据。
            gather_outer_cfg.flags = d_flags;

            // 一步里只有最后启动的那个内核负责同步并把发散标志读回宿主，
            // 否则同一份 mask 会被读两次、同一步被同步两遍。
            auto attach_launchers = [&](backend::GpuCollisionSweep& sweep,
                                        bool use_inner_list,
                                        backend::GpuGatherConfig gather,
                                        bool reset_buffers, bool report) {
                const core::Index count = use_inner_list ? N_inner : N_outer;
                // 设备 mask 的宿主镜像：scheme 在 Swap 阶段读它决定是否提交这一步。
                auto err_slot = sweep.error_slot();
                auto idx_list = use_inner_list ? st.d_inner_idx : st.d_outer_idx;

                auto launcher = [d_pdf   = st.d_pdf,
                                 d_macro = st.d_macro,
                                 d_force = st.d_force,
                                 d_params = st.d_params,
                                 d_err_mask = st.d_err_mask,
                                 idx_list, count,
                                 lattice_tag, collision, N_total,
                                 force_bytes_gpu, gather,
                                 reset_buffers, report, err_slot]
                (int parity, void* st_void) {
                    cudaStream_t stream = static_cast<cudaStream_t>(st_void);

                    if (reset_buffers) {
                        if (d_force && force_bytes_gpu > 0)
                            cudaMemsetAsync(d_force, 0, force_bytes_gpu, stream);
                        cudaMemsetAsync(d_err_mask.get(), 0, sizeof(uint64_t), stream);
                        *err_slot = 0;
                    }

                    backend::launch_gpu_collision(
                        lattice_tag, collision,
                        d_pdf, d_macro, d_force,
                        d_params.get(), d_err_mask.get(),
                        idx_list.get(), count, N_total,
                        parity, gather, stream);

                    if (!report) return;

                    cudaError_t sync_err = cudaStreamSynchronize(stream);
                    if (sync_err != cudaSuccess) {
                        OPENCAL_ERROR("GPU stream sync failed: ", cudaGetErrorString(sync_err));
                        return;
                    }

                    uint64_t host_err = 0;
                    cudaMemcpy(&host_err, d_err_mask.get(), sizeof(uint64_t),
                               cudaMemcpyDeviceToHost);
                    *err_slot = host_err;
                    if (host_err) {
                        OPENCAL_ERROR("GPU stability violation at parity ", parity,
                                      ": mask=", host_err);
                    }
                };

                sweep.add_gpu(std::move(launcher),
                              static_cast<void*>(dev.compute_stream));
            };

            attach_launchers(*gpu_sweep, true, gather_cfg,
                             /*reset_buffers=*/true, /*report=*/N_outer == 0);
            if (N_inner > 0)
                register_sweep(ctx, SweepPhase::InnerCollision, gpu_sweep,
                               "gpu_collision");

            // ── 外侧节点：同一个核的 bounds-checked 分支，独立的扫 ──
            if (N_outer > 0) {
                auto gpu_outer_sweep = std::make_shared<backend::GpuCollisionSweep>();
                gpu_outer_sweep->set_scheme(d.engine);
                {
                    auto coll_type = collision_type;
                    auto d_params_shared = st.d_params;
                    gpu_outer_sweep->set_param_uploader(
                        [&d, d_params_shared, &s, coll_type, lt = d.lattice_tag]() {
                            reupload_collision_params(coll_type, d, s, lt,
                                                      d_params_shared.get());
                        });
                }
                attach_launchers(*gpu_outer_sweep, false, gather_outer_cfg,
                                 /*reset_buffers=*/false, /*report=*/true);
                register_sweep(ctx, SweepPhase::OuterCollision, gpu_outer_sweep,
                               "gpu_collision_outer");
                OPENCAL_INFO("GPU sweep '", d.name, "': lattice=",
                             lattice_name(lattice_tag), " N_inner=",
                             static_cast<long long>(N_inner), " N_outer=",
                             static_cast<long long>(N_outer));
            } else {
                OPENCAL_INFO("GPU sweep '", d.name, "': lattice=",
                             lattice_name(lattice_tag), " N_inner=",
                             static_cast<long long>(N_inner));
            }

            // ── D2H fetch callbacks ──
            {
                auto& fp = gpu_sweep->fetch_policy();
                auto stream0 = dev.compute_stream;

                fp.fetch_macro = [d_macro = st.d_macro,
                                  h_macro, sz_macro, stream0]() {
                    cudaMemcpyAsync(h_macro->data(), d_macro,
                                    sz_macro, cudaMemcpyDeviceToHost, stream0);
                    cudaStreamSynchronize(stream0);
                };

                fp.fetch_pdf = [d_pdf = st.d_pdf,
                                h_pdf, sz_pdf, stream0]() {
                    cudaMemcpyAsync(h_pdf->data(), d_pdf,
                                    sz_pdf, cudaMemcpyDeviceToHost, stream0);
                    cudaStreamSynchronize(stream0);
                };
            }

            // 设备侧 halo 交换的绑定：交换直接读设备上的分布函数，宿主副本在
            // 两步之间是过期的（只在观测/断点时 D2H 下来）。
            communication::GpuHaloBinding binding;
            binding.dist      = &d;
            binding.device_id = dev.gpu_id;
            binding.stream    = dev.compute_stream;
            binding.d_pdf     = st.d_pdf;
            binding.d_macro   = st.d_macro;
            binding.num_nodes = blk.num_nodes();
            binding.q         = d.q();
            ctx.gpu_halo_bindings.push_back(binding);
        }
        }
        ctx.select_block(0);

        OPENCAL_INFO_ALL("GPU sweeps initialized on device ", gpu_id);

        // Backend: Cuda 却没有一个分布落到设备上，说明碰撞类型或配置不支持，
        // 此时静默跑 CPU 会让用户以为在跑 GPU。宁可在这里失败。
        ASSERT_ENSURE(!ctx.gpu_collision_sweeps.empty(),
                      ConfigValidationFailed, "Execution.Backend",
                      "Backend: Cuda produced no device collision sweep; "
                      "check the collision model and the distribution list");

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

        // The distribution payload is fetched only when an observer declares
        // that it reads it; a snapshot writer is the case that does.
        sim.driver->set_pdf_fetch_callback(
            [gpu_collision_sweeps = ctx.gpu_collision_sweeps]() {
                for (auto& sw : gpu_collision_sweeps)
                    if (sw)
                        sw->fetch_policy().fetch_pdf_if_needed();
            });
    }
#endif // OPENCAL_ENABLE_CUDA
}

// ═══ 9. collision sweeps ═══

static void compile_collision_sweeps(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;
    const std::string sgs_type =
        core::get_val_or<std::string>(ctx.root, "Physics.Sgs", "None");

    auto make_sweep = [&](core::IPdfEngine &step, auto span) -> std::shared_ptr<core::ISweep>
    {
        auto kind = BackendKind::CpuSerial;
        if (s.backend == BackendKind::CpuOmp)
            kind = BackendKind::CpuOmp;
        if (auto* pdf = dynamic_cast<scheme::IPdfScheme*>(&step))
            pdf->set_backend(kind);
        return std::make_shared<pipeline::DynamicsSweep>(step, span);
    };

    const auto body_force_cfg = core::get_vec_or<core::real_t, 3>(
        ctx.root, "Physics.BodyForce", core::Vector<core::real_t, 3>{});
    bool has_body_force = false;
    for (int d = 0; d < 3; ++d)
        has_body_force = has_body_force || body_force_cfg[d] != core::real_t(0);

    // 扫部绑定的是块的分布视图与索引表，因此逐块创建。
    for (std::size_t bi = 0; bi < sim.blocks.size(); ++bi)
    {
    ctx.select_block(bi);
    auto& blk = ctx.block();
    auto& idx_lists = *blk.index_lists;

    for (int i = 0; i < static_cast<int>(blk.distributions.size()); ++i)
    {
        auto &d = blk.distributions[i];

        // Build the update scheme if the model did not install one.  A block
        // that carries scalar fields is a scalar block even when it also has a
        // macro view (phase-field), so test it first.
        if (!d.engine)
        {
            if (!d.scalar_views.empty())
            {
                auto &fluid_macro = *blk.distributions[0].macro_view;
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
                    d.lattice_tag, d.collision_type, sgs_type, s.backend,
                    d.pdf_view_any(), *d.macro_view, d.omega(),
                    has_body_force);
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
        if (auto* pdf = dynamic_cast<scheme::IPdfScheme*>(d.engine.get())) {
            pdf->configure(ctx.model.physics_config());
            // 碰撞拉取要靠标志场识别物理面包络；必须在任何一步执行前绑定。
            pdf->set_flag_field(blk.flag_field.get());
        }

        if (!d.engine)
            continue;

#ifdef OPENCAL_ENABLE_CUDA
        bool const use_gpu = (s.backend == BackendKind::Cuda);
#else
        bool const use_gpu = false;
#endif
        auto fluid_all = idx_lists.fluid();

        if (!use_gpu)
        {
            bool is_primary = (d.lattice_tag == blk.distributions[0].lattice_tag);
            auto inner = idx_lists.inner_nodes();
            auto outer = idx_lists.outer_nodes();

            if (is_primary && !inner.empty() && !outer.empty())
            {
                dispatch_by_lattice(d.lattice_tag, [&](auto lat)
                                    {
                register_sweep(ctx, SweepPhase::InnerCollision,
                               make_sweep(*d.engine, inner),
                               d.name + ":inner");
                register_sweep(ctx, SweepPhase::OuterCollision,
                               make_sweep(*d.engine, outer),
                               d.name + ":outer"); });
            }
            else if (!fluid_all.empty())
            {
                dispatch_by_lattice(d.lattice_tag, [&](auto lat)
                                    { register_sweep(ctx, SweepPhase::InnerCollision,
                                                     make_sweep(*d.engine, fluid_all),
                                                     d.name); });
            }
        }
        // Backend: Cuda 时外侧节点由 compile_gpu_setup 注册的设备扫部处理：
        // gather 偏移在数组边界不成立，同一个核的 bounds-checked 分支按坐标
        // 回绕/半程反弹，与上面的宿主路径逐行同义。这里再注册一份宿主扫部
        // 只会写进设备读不到的副本。
    }
    }
    ctx.select_block(0);
}

// ═══ 10. Boundaries ═══

static void compile_boundaries(CompileContext& ctx)
{
    auto& s = ctx.spec;
    auto& sim = ctx.sim;

    // 边界作用于本块的索引表与标志场（区域在分解后只保留本块节点），
    // 因此逐块注册。
    for (std::size_t bi = 0; bi < sim.blocks.size(); ++bi)
    {
    ctx.select_block(bi);
    auto& blk = ctx.block();
    auto& idx_lists = *blk.index_lists;

    for (const auto &zd : ctx.prep->zones)
    {
        if (zd.boundary_kind.empty())
            continue;

        // Resolved once per zone; both the device lookup and the host registry
        // below select on the kind, so the two paths cannot disagree about what
        // the zone name means.
        const BoundaryKind kind = boundaries::parse_boundary_kind(zd.boundary_kind);
        auto indices = idx_lists.get_nodes(zd.flag_type);
        if (indices.empty())
            continue;

        auto vec = std::vector<core::Index>(indices.begin(), indices.end());

#ifdef OPENCAL_ENABLE_CUDA
        bool use_gpu_boundaries = (s.backend == BackendKind::Cuda);

        if (use_gpu_boundaries) {
            auto lattice_tag = blk.distributions[0].lattice_tag;
            auto* entry = backend::GpuBoundaryRegistry::instance().find(
                backend::GpuBoundaryKey{kind, lattice_tag});

            if (!ctx.gpu_boundary_sweeps.empty()) {
                // 设备持有权威状态：宿主 sweep 改的是过期副本，等于这条边界被
                // 静默丢弃。没有内核就立刻失败，让用户补内核或换 CPU 后端。
                ASSERT_ENSURE(entry != nullptr, ConfigValidationFailed,
                              "Zones.boundary",
                              "boundary '" + zd.boundary_kind +
                                  "' has no device kernel for " +
                                  std::string(lattice_name(lattice_tag)) +
                                  "; run this case with CpuSerial or CpuOmp");
                OPENCAL_TRACE("GPU boundary '", zd.boundary_kind, "' zone='", zd.name,
                            "' N=", static_cast<long long>(vec.size()),
                            " flag_type=", static_cast<int>(zd.flag_type),
                            " lattice=", lattice_name(lattice_tag));
                core::Index N = static_cast<core::Index>(vec.size());
                core::Index N_indices = N;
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
                if (kind == BoundaryKind::MovingWall) {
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
                } else if (kind == BoundaryKind::VelocityInlet) {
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
                } else if (kind == BoundaryKind::ConvectiveOutlet) {
                    backend::DeviceConvectiveOutflowParams hp;
                    core::Index stride = 1;
                    if (zd.wall_axis == 0) stride = 1;
                    else if (zd.wall_axis == 1) stride = blk.nx;
                    else stride = blk.nx * blk.ny;
                    hp.interior_offset = static_cast<core::Index>(zd.wall_dir) * stride;
                    OPENCAL_CUDA_CHECK(
                        cudaMalloc(&d_boundary_params, sizeof(hp)),
                        "boundary/cudaMalloc ConvectiveOutflow params");
                    OPENCAL_CUDA_CHECK(
                        cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                   cudaMemcpyHostToDevice),
                        "boundary/cudaMemcpy ConvectiveOutflow params");
                } else if (kind == BoundaryKind::ZeroGradientOutlet) {
                    backend::DeviceZeroGradientParams hp;
                    hp.nx = blk.nx;
                    hp.ny = blk.ny;
                    hp.dir_x = (zd.wall_axis == 0) ? zd.wall_dir : 0;
                    hp.dir_y = (zd.wall_axis == 1) ? zd.wall_dir : 0;
                    hp.dir_z = (zd.wall_axis == 2) ? zd.wall_dir : 0;
                    OPENCAL_CUDA_CHECK(
                        cudaMalloc(&d_boundary_params, sizeof(hp)),
                        "boundary/cudaMalloc ZeroGradient params");
                    OPENCAL_CUDA_CHECK(
                        cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                   cudaMemcpyHostToDevice),
                        "boundary/cudaMemcpy ZeroGradient params");
                } else if (kind == BoundaryKind::PressureOutlet) {
                    backend::DeviceAntiBounceBackParams hp;
                    hp.rho = zd.density > 0 ? static_cast<core::real_t>(zd.density) : core::real_t(1.0);
                    OPENCAL_CUDA_CHECK(
                        cudaMalloc(&d_boundary_params, sizeof(hp)),
                        "boundary/cudaMalloc Pressure_AntiBB params");
                    OPENCAL_CUDA_CHECK(
                        cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                   cudaMemcpyHostToDevice),
                        "boundary/cudaMemcpy Pressure_AntiBB params");
                } else if (kind == BoundaryKind::NeeVelocityInlet) {
                    backend::DeviceNeeInletParams hp;
                    hp.u[0] = static_cast<core::real_t>(zd.velocity[0]);
                    hp.u[1] = static_cast<core::real_t>(zd.velocity[1]);
                    hp.u[2] = static_cast<core::real_t>(zd.velocity[2]);
                    core::Index stride = 1;
                    if (zd.wall_axis == 0) stride = 1;
                    else if (zd.wall_axis == 1) stride = blk.nx;
                    else stride = blk.nx * blk.ny;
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
                    // 索引是块的本地索引，只能挂到本块自己的设备数组上。
                    if (bd.block != ctx.block_index) continue;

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
                         d_par   = d_param_ptr,
                         Nx = blk.nx, Ny = blk.ny, Nz = blk.nz,
                         PerX = blk.per_x, PerY = blk.per_y, PerZ = blk.per_z]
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
                            args.nx        = Nx;
                            args.ny        = Ny;
                            args.nz        = Nz;
                            args.per_x     = PerX;
                            args.per_y     = PerY;
                            args.per_z     = PerZ;
                            launcher(args, static_cast<cudaStream_t>(st_void));
                        },
                        sim.device_assemblies.empty() ? nullptr
                            : static_cast<void*>(sim.device_assemblies[0].compute_stream));
                }
            } else
            {
                // 没有任何分布落到设备上（碰撞模型或配置不支持），宿主就是
                // 权威状态，所有边界和 CPU 后端一样在宿主上执行。
                dispatch_by_lattice(blk.distributions[0].lattice_tag, [&](auto lat) {
                    using L = typename decltype(lat)::type;
                    auto& pdfs = blk.distributions[0].pdf_view<L>();
                    auto& macro = *blk.distributions[0].macro_view;
                    using BoundaryConditionRegistry = core::Registry<
                        BoundaryKind,
                        std::unique_ptr<opencal::boundaries::DistributionBoundaryCondition>,
                        opencal::representation::pdf::PdfView<L>&,
                        opencal::representation::pdf::MacroView&,
                        const domain::FlagField&, core::span<const core::Index>,
                        const preprocessing::ZoneDescriptor&,
                        core::Index, core::Index, core::Index>;
                    auto bc = BoundaryConditionRegistry::instance().try_create(
                        kind, pdfs, macro,
                        *blk.flag_field,
                        core::span<const core::Index>(vec.data(), vec.size()),
                        zd, blk.nx, blk.ny, blk.nz);
                    ASSERT_ENSURE(
                        bc != nullptr, ConfigValidationFailed, "Zones.boundary",
                        "unsupported boundary condition '" + zd.boundary_kind +
                            "' for the Pdf representation");
                    register_sweep(ctx, SweepPhase::Boundary,
                        std::make_shared<pipeline::BoundarySweep>(std::move(bc)),
                        zd.boundary_kind);
                });
            }
        } else
#endif // OPENCAL_ENABLE_CUDA
        {
            // ── CPU boundary path ──
            dispatch_by_lattice(blk.distributions[0].lattice_tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            auto& pdfs = blk.distributions[0].pdf_view<L>();
            auto& macro = *blk.distributions[0].macro_view;
            using BoundaryConditionRegistry = core::Registry<
                BoundaryKind,
                std::unique_ptr<opencal::boundaries::DistributionBoundaryCondition>,
                opencal::representation::pdf::PdfView<L>&,
                opencal::representation::pdf::MacroView&,
                const domain::FlagField&, core::span<const core::Index>,
                const preprocessing::ZoneDescriptor&,
                core::Index, core::Index, core::Index>;
            auto bc = BoundaryConditionRegistry::instance().try_create(
                kind, pdfs, macro, *blk.flag_field,
                core::span<const core::Index>(vec.data(), vec.size()),
                zd, blk.nx, blk.ny, blk.nz);
            ASSERT_ENSURE(
                bc != nullptr, ConfigValidationFailed, "Zones.boundary",
                "unsupported boundary condition '" + zd.boundary_kind +
                    "' for the Pdf representation");
            register_sweep(ctx, SweepPhase::Boundary,
                std::make_shared<pipeline::BoundarySweep>(std::move(bc)),
                zd.boundary_kind);
            });
        }
    }
    }
    ctx.select_block(0);

#ifdef OPENCAL_ENABLE_CUDA
    // Register GPU boundary sweeps to Scheduler Phase B1
    int gpu_boundary_total = 0;
    for (auto& gbs : ctx.gpu_boundary_sweeps) {
        if (gbs && gbs->count() > 0) {
            register_sweep(ctx, SweepPhase::Boundary, gbs,
                           "gpu_boundary");
            gpu_boundary_total += static_cast<int>(gbs->count());
        }
    }
    OPENCAL_TRACE("GPU boundaries registered: sweeps=", ctx.gpu_boundary_sweeps.size(),
                  " total_boundary_ops=", gpu_boundary_total);
#endif
}

// ═══ 11. Observers ═══

// ═══ 12. Convergence ═══

static void compile_convergence(
    CompileContext& ctx,
    pipeline::Observation& observations)
{
    // 收敛判据覆盖本 rank 的全部块：每块一份宏观入口，节点表回填为本块的
    // 流体节点。只取第一块会漏掉其他块的贡献；用整块视图（含 halo 与固壁）
    // 会让同一格子随分解被重复统计，残差随分解方式漂移。
    if (std::holds_alternative<std::monostate>(ctx.spec.convergence.config))
        return;

    // 监控与观测器共用同一个服务对象；PDF 的视图缓存前提因此只有一处。
    auto& services = pipeline::ensure_observation_services(ctx.sim);
    auto samples = observers::make_sample_targets(ctx.sim, services);
    observers::fill_fluid_nodes(samples);
    pipeline::compile_convergence(ctx.spec, ctx.root, ctx.sim,
                                  std::move(samples), ctx.output_dir,
                                  observations);
}

// ═══ 13. MPI Halo exchange ═══

static void compile_mpi_halo(CompileContext& ctx, scheme::PdfScheme& pdf)
{
#ifdef OPENCAL_ENABLE_MPI
    if (ctx.use_mpi && !ctx.local_domain.blocks.empty()) {
        auto transport = communication::create_transport(ctx.local_domain.blocks);
        auto pack_mode = core::get_val_or<std::string>(ctx.root,
            "Execution.Communication.PdfMode", std::string("FullPdf"));

        std::unique_ptr<communication::IHaloPackStrategy> pack_strat;
#ifdef OPENCAL_ENABLE_CUDA
        // GPU 后端里分布函数只在设备上推进，宿主副本要等观测才 D2H 下来；用宿主
        // codec 打包会把上一步的副本发出去。这里换成绑到设备指针的 codec：打包
        // 在设备上做，宿主缓冲只做 MPI 的传输载体。
        if (ctx.spec.backend == BackendKind::Cuda && !ctx.gpu_halo_bindings.empty()) {
            ASSERT_ENSURE(pack_mode == "FullPdf", ConfigValidationFailed,
                          "Execution.Communication.PdfMode",
                          "the Cuda backend exchanges distribution functions; "
                          "PdfMode must be FullPdf");
            pack_strat = std::make_unique<communication::GpuHaloPackStrategy>(
                ctx.gpu_halo_bindings);
        } else
#endif
        {
            pack_strat = communication::create_pack_strategy(pack_mode);
        }

        auto halo_xchg = std::make_shared<communication::MpiHaloExchange>();
        halo_xchg->init(std::move(ctx.local_domain), ctx.sim,
                        std::move(transport), std::move(pack_strat));

        pdf.set_halo_exchange(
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

    OPENCAL_INFO("── Diagnostic Dashboard ──");
    OPENCAL_INFO("  Global grid: ", static_cast<long long>(ctx.global_domain.Nx),
                 " × ", static_cast<long long>(ctx.global_domain.Ny),
                 " × ", static_cast<long long>(ctx.global_domain.Nz));
    OPENCAL_INFO("  Dx = ", s.grid.dx[0]);
    for (const auto &blk : ctx.sim.blocks)
    {
        OPENCAL_INFO("  Block ", static_cast<long long>(blk.block_id()), ": ",
                     static_cast<long long>(blk.nx), " × ",
                     static_cast<long long>(blk.ny), " × ",
                     static_cast<long long>(blk.nz),
                     "  nodes=", static_cast<long long>(blk.num_nodes()),
                     "  distributions=", static_cast<int>(blk.distributions.size()));
        for (const auto &d : blk.distributions)
        {
            OPENCAL_INFO("    [", d.name, "] ", lattice_name(d.lattice_tag),
                         " macro=", d.has_macro_fields, " force=", d.has_force_field,
                         " tau=", d.tau, " omega=", d.omega());
        }
    }
    OPENCAL_INFO("──────────────────────────────");
}

} // anonymous namespace

namespace pipeline {

std::shared_ptr<core::IStepScheme> SchemeRegistry::build_pdf(SchemeBuildContext& ctx)
{
    auto* state = ctx.compile;
    ASSERT_ENSURE(state != nullptr, InvalidArgument, "SchemeBuildContext",
                  "PDF builder requires the in-flight compile context");
    return assemble_pdf_scheme(*state, ctx.observations);
}

} // namespace pipeline

} // namespace opencal
