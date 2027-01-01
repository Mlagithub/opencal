#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/backend/cuda_device_buffer.hpp>
#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/backend/gpu_shan_chen.cuh>
#include <OpenCAL/backend/gpu_sweep.hpp>
#include <OpenCAL/backend/gpu_sweep_boundary.hpp>
#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/communication/block_halo_engine.hpp>
#include <OpenCAL/communication/block_halo_plan.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice/D3Q7.hpp>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/link_table.hpp>
#include <OpenCAL/dynamics/rules/cumulant_rule.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/pdf/gpu_halo_codec.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pdf_builder_internal.hpp"

namespace opencal
{
    // ═══ 8. GPU setup (gather offsets + collision sweeps) ═══

#ifdef OPENCAL_ENABLE_CUDA

    namespace
    {
        /// Device-resident scalar pseudopotential codec for the shared halo
        /// engine.  One value per halo node; host staging goes through a
        /// persistent pinned buffer so the MPI path never touches pageable
        /// memory.  Gather/scatter reuse the Shan-Chen scalar copy kernel.
        class PsiHaloCodec final : public communication::IHaloCodec
        {
          public:
            PsiHaloCodec(core::real_t *d_psi, cudaStream_t stream) : d_psi_(d_psi), stream_(stream)
            {
            }

            ~PsiHaloCodec() override
            {
                if (stream_)
                    cudaStreamSynchronize(stream_);
                for (auto &entry : node_cache_)
                    if (entry.second)
                        cudaFree(entry.second);
                node_cache_.clear();
                if (d_iota_)
                    cudaFree(d_iota_);
                if (d_scratch_)
                    cudaFree(d_scratch_);
                if (h_pinned_)
                    cudaFreeHost(h_pinned_);
            }

            core::Index payload_size() const override
            {
                return 1;
            }

            void pack(core::span<const core::Index> nodes, core::real_t *out,
                      int /*parity*/) const override
            {
                const core::Index n = static_cast<core::Index>(nodes.size());
                if (n == 0)
                    return;
                ensure_scratch(n);
                const core::Index *d_nodes = cached_nodes(nodes);
                // gather d_psi[nodes] into d_scratch_[0..n)
                backend::launch_sc_copy_psi_pairs(d_scratch_, d_psi_, d_iota_, d_nodes, n, stream_);
                const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(core::real_t);
                check(
                    cudaMemcpyAsync(h_pinned_, d_scratch_, bytes, cudaMemcpyDeviceToHost, stream_),
                    "psi halo pack D2H");
                check(cudaStreamSynchronize(stream_), "psi halo pack sync");
                std::memcpy(out, h_pinned_, bytes);
            }

            void unpack(core::span<const core::Index> nodes, const core::real_t *in,
                        int /*parity*/) override
            {
                const core::Index n = static_cast<core::Index>(nodes.size());
                if (n == 0)
                    return;
                ensure_scratch(n);
                const core::Index *d_nodes = cached_nodes(nodes);
                const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(core::real_t);
                std::memcpy(h_pinned_, in, bytes);
                check(
                    cudaMemcpyAsync(d_scratch_, h_pinned_, bytes, cudaMemcpyHostToDevice, stream_),
                    "psi halo unpack H2D");
                backend::launch_sc_copy_psi_pairs(d_psi_, d_scratch_, d_nodes, d_iota_, n, stream_);
                check(cudaStreamSynchronize(stream_), "psi halo unpack sync");
            }

            void synchronize_device() const override
            {
                check(cudaStreamSynchronize(stream_), "psi halo stream sync");
            }

          private:
            struct NodeKey
            {
                const core::Index *data = nullptr;
                std::size_t size = 0;
                bool operator==(const NodeKey &other) const noexcept
                {
                    return data == other.data && size == other.size;
                }
            };
            struct NodeKeyHash
            {
                std::size_t operator()(const NodeKey &key) const noexcept
                {
                    std::size_t h = std::hash<const void *>{}(key.data);
                    h ^= std::hash<std::size_t>{}(key.size) + 0x9e3779b97f4a7c15ULL + (h << 6) +
                         (h >> 2);
                    return h;
                }
            };

            static void check(cudaError_t status, const char *what)
            {
                if (status != cudaSuccess)
                    throw DeviceError(std::string("psi halo: ") + what + ": " +
                                      cudaGetErrorString(status));
            }

            const core::Index *cached_nodes(core::span<const core::Index> nodes) const
            {
                const NodeKey key{nodes.data(), nodes.size()};
                auto it = node_cache_.find(key);
                if (it != node_cache_.end())
                    return it->second;
                core::Index *d_ptr = nullptr;
                const std::size_t bytes = nodes.size() * sizeof(core::Index);
                check(cudaMalloc(&d_ptr, bytes), "node list alloc");
                check(cudaMemcpyAsync(d_ptr, nodes.data(), bytes, cudaMemcpyHostToDevice, stream_),
                      "node list upload");
                node_cache_.emplace(key, d_ptr);
                return d_ptr;
            }

            void ensure_scratch(core::Index n) const
            {
                if (n <= capacity_)
                    return;
                if (stream_)
                    cudaStreamSynchronize(stream_);
                if (d_iota_)
                    cudaFree(d_iota_);
                if (d_scratch_)
                    cudaFree(d_scratch_);
                if (h_pinned_)
                    cudaFreeHost(h_pinned_);
                d_iota_ = nullptr;
                d_scratch_ = nullptr;
                h_pinned_ = nullptr;
                const std::size_t count = static_cast<std::size_t>(n);
                check(cudaMalloc(&d_iota_, count * sizeof(core::Index)), "iota alloc");
                std::vector<core::Index> iota(count);
                for (std::size_t i = 0; i < count; ++i)
                    iota[i] = static_cast<core::Index>(i);
                check(cudaMemcpy(d_iota_, iota.data(), count * sizeof(core::Index),
                                 cudaMemcpyHostToDevice),
                      "iota upload");
                check(cudaMalloc(&d_scratch_, count * sizeof(core::real_t)), "scratch alloc");
                check(cudaHostAlloc(reinterpret_cast<void **>(&h_pinned_),
                                    count * sizeof(core::real_t), cudaHostAllocDefault),
                      "pinned staging alloc");
                capacity_ = n;
            }

            core::real_t *d_psi_ = nullptr;
            cudaStream_t stream_ = nullptr;
            mutable std::unordered_map<NodeKey, core::Index *, NodeKeyHash> node_cache_;
            mutable core::Index *d_iota_ = nullptr;
            mutable core::real_t *d_scratch_ = nullptr;
            mutable core::real_t *h_pinned_ = nullptr;
            mutable core::Index capacity_ = 0;
        };
    } // namespace

    /// Body force advertised by the distribution's PDF scheme (zero otherwise).
    static core::Vector<core::real_t, 3> scheme_body_force(
        const SimulationAssembly::Distribution &d)
    {
        if (auto *pdf = dynamic_cast<const opencal::scheme::IPdfScheme *>(d.engine.get()))
            return pdf->body_force();
        return {};
    }

    /// Build collision parameter POD and upload to device (initial allocation).
    /// Returns shared_ptr with cudaFree deleter.
    static std::shared_ptr<void> make_collision_params_device(const std::string &coll_type,
                                                              SimulationAssembly::Distribution &d,
                                                              const Config &s)
    {
        // ── BGK / Regularized / Smagorinsky / Wale / CentralMoment ──────
        if (coll_type == "BGK" || coll_type == "Regularized" || coll_type == "Smagorinsky" ||
            coll_type == "Wale" || coll_type == "CentralMoment")
        {
            backend::DeviceBgkParams hp;
            hp.omega = d.omega();
            hp.tau = d.tau;
            hp.body_force = scheme_body_force(d);
            auto *raw = backend::upload_device_params(hp);
            return std::shared_ptr<void>(raw, [](void *p) { cudaFree(p); });
        }
        if (coll_type == "TRT")
        {
            backend::DeviceTrtParams hp;
            hp.omega_plus = d.omega();
            core::real_t tau_plus = d.tau;
            core::real_t lambda = (d.d() == 2) ? core::real_t(0.25) : core::real_t(1.0 / 12.0);
            core::real_t tau_minus = core::real_t(0.5) + lambda / (tau_plus - core::real_t(0.5));
            hp.omega_minus = core::real_t(1.0) / tau_minus;
            hp.body_force = scheme_body_force(d);
            auto *raw = backend::upload_device_params(hp);
            return std::shared_ptr<void>(raw, [](void *p) { cudaFree(p); });
        }
        if (coll_type == "MRT")
        {
            backend::DeviceMrtParams hp{};
            int Q = d.q();
            core::real_t s_nu = d.omega();
            auto s_q = [](core::real_t sn) -> core::real_t
            { return core::real_t(8.0) * (core::real_t(2.0) - sn) / (core::real_t(8.0) - sn); };
            if (Q >= 9)
            {
                hp.s[0] = 0;
                hp.s[1] = core::real_t(1.19);
                hp.s[2] = core::real_t(1.4);
                hp.s[3] = 0;
                hp.s[4] = s_q(s_nu);
                hp.s[5] = 0;
                hp.s[6] = s_q(s_nu);
                hp.s[7] = s_nu;
                hp.s[8] = s_nu;
            }
            hp.body_force = scheme_body_force(d);
            auto *raw = backend::upload_device_params(hp);
            return std::shared_ptr<void>(raw, [](void *p) { cudaFree(p); });
        }
        if (coll_type == "Cumulant")
        {
            backend::DeviceCumulantParams hp;
            hp.omega_nu = d.omega();
            hp.omega_bulk = opencal::dynamics::rules::cumulant::omega_bulk;
            hp.omega_3 = core::real_t(1.0);
            hp.omega_4 = core::real_t(1.0);
            hp.body_force = scheme_body_force(d);
            auto *raw = backend::upload_device_params(hp);
            return std::shared_ptr<void>(raw, [](void *p) { cudaFree(p); });
        }
        // "Smagorinsky" / "Wale" 已迁移至 combinator (DeviceBgkParams),
        // 由 BGK 分支处理 — Cs/Cw 由组合子类型内嵌。

        // Fallback
        backend::DeviceBgkParams hp;
        hp.omega = d.omega();
        hp.tau = d.tau;
        auto *raw = backend::upload_device_params(hp);
        return std::shared_ptr<void>(raw, [](void *p) { cudaFree(p); });
    }

    /// Re-upload collision parameters to an existing device pointer.
    static void reupload_collision_params(const std::string &coll_type,
                                          SimulationAssembly::Distribution &d, const Config &s,
                                          LatticeTag lattice_tag, void *d_params)
    {
        if (coll_type == "BGK" || coll_type == "Regularized" || coll_type == "Smagorinsky" ||
            coll_type == "Wale" || coll_type == "CentralMoment")
        {
            backend::DeviceBgkParams hp;
            hp.omega = d.omega();
            hp.tau = d.tau;
            hp.body_force = scheme_body_force(d);
            cudaMemcpy(d_params, &hp, sizeof(backend::DeviceBgkParams), cudaMemcpyHostToDevice);
        }
        else if (coll_type == "TRT")
        {
            backend::DeviceTrtParams hp;
            hp.omega_plus = d.omega();
            core::real_t tau_plus = d.tau;
            core::real_t lambda = (d.d() == 2) ? core::real_t(0.25) : core::real_t(1.0 / 12.0);
            core::real_t tau_minus = core::real_t(0.5) + lambda / (tau_plus - core::real_t(0.5));
            hp.omega_minus = core::real_t(1.0) / tau_minus;
            hp.body_force = scheme_body_force(d);
            cudaMemcpy(d_params, &hp, sizeof(backend::DeviceTrtParams), cudaMemcpyHostToDevice);
        }
        else if (coll_type == "MRT")
        {
            backend::DeviceMrtParams hp{};
            int Q = d.q();
            core::real_t s_nu = d.omega();
            auto s_q = [](core::real_t sn) -> core::real_t
            { return core::real_t(8.0) * (core::real_t(2.0) - sn) / (core::real_t(8.0) - sn); };
            if (Q >= 9)
            {
                hp.s[0] = 0;
                hp.s[1] = core::real_t(1.19);
                hp.s[2] = core::real_t(1.4);
                hp.s[3] = 0;
                hp.s[4] = s_q(s_nu);
                hp.s[5] = 0;
                hp.s[6] = s_q(s_nu);
                hp.s[7] = s_nu;
                hp.s[8] = s_nu;
            }
            hp.body_force = scheme_body_force(d);
            cudaMemcpy(d_params, &hp, sizeof(backend::DeviceMrtParams), cudaMemcpyHostToDevice);
        }
        else if (coll_type == "Cumulant")
        {
            backend::DeviceCumulantParams hp;
            hp.omega_nu = d.omega();
            hp.omega_bulk = opencal::dynamics::rules::cumulant::omega_bulk;
            hp.omega_3 = core::real_t(1.0);
            hp.omega_4 = core::real_t(1.0);
            hp.body_force = scheme_body_force(d);
            cudaMemcpy(d_params, &hp, sizeof(backend::DeviceCumulantParams),
                       cudaMemcpyHostToDevice);
        } // "Smagorinsky" / "Wale" 已迁移至 combinator — 由 BGK 分支处理 DeviceBgkParams
    }

#endif // OPENCAL_ENABLE_CUDA

    void compile_pdf_gpu_setup(CompileContext &ctx)
    {
#if !defined(OPENCAL_ENABLE_CUDA)
        // 未编译 CUDA 时装配代码整个不存在。显式拒绝而不是安静地跑 CPU：
        // 用户既然写了 Backend: Cuda，物理算例就该按 GPU 的语义执行。
        ASSERT_ENSURE(ctx.spec.backend != BackendKind::Cuda, ConfigValidationFailed,
                      "Execution.Backend",
                      "this build has no CUDA backend; configure with "
                      "-DOPENCAL_ENABLE_CUDA=ON, or use CpuSerial / CpuOmp");
#endif
#ifdef OPENCAL_ENABLE_CUDA
        auto &s = ctx.spec;
        auto &sim = ctx.sim;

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
            ASSERT_ENSURE(cnt_err == cudaSuccess && device_count >= 1, MemoryAllocationFailed,
                          "Execution.Backend",
                          std::string("Backend: Cuda needs a usable device, but none is "
                                      "visible (") +
                              cudaGetErrorString(cnt_err) + ")");

            // rank 与设备取模配对：一台机器上开多个 rank 时各占一张卡；rank 多于
            // 卡数就复用同一张卡，仍然正确，只是要互相争用显存与算力。
            const int rank = communication::MpiGuard::instance().rank();
            const int gpu_id = rank % device_count;
            OPENCAL_INFO_ALL("GPU backend: rank ", rank, " runs on device ", gpu_id, " (of ",
                             device_count, ")");

            using backend::DeviceAssembly;
            using backend::DeviceFieldStorage;

            ctx.gpu_halo_bindings.clear();

            // ── Create the DeviceAssembly ──
            sim.device_assemblies.clear();
            sim.device_assemblies.emplace_back();
            {
                DeviceAssembly &asm_ = sim.device_assemblies.back();
                asm_.gpu_id = gpu_id;
                cudaError_t se = cudaSetDevice(gpu_id);
                ASSERT_ENSURE(se == cudaSuccess, MemoryAllocationFailed, "Execution.Backend",
                              std::string("cudaSetDevice(") + std::to_string(gpu_id) +
                                  ") failed: " + cudaGetErrorString(se));
                cudaError_t err = cudaStreamCreate(&asm_.compute_stream);
                ASSERT_ENSURE(err == cudaSuccess, MemoryAllocationFailed, "Execution.Backend",
                              std::string("cudaStreamCreate failed: ") + cudaGetErrorString(err));
                asm_.halo_stream = std::make_shared<communication::GpuHaloStream>();
                asm_.halo_stream->create(gpu_id);
            }
            DeviceAssembly &dev = sim.device_assemblies.front();
            // Deferred Shan-Chen entries so multi-block runs execute Pass 1 for
            // all blocks, exchange scalar d_psi halos on-device, and then run
            // Pass 2 without cross-block races.
            struct PendingScBlock
            {
                std::size_t block_ordinal = 0;
                std::size_t dist_index = 0;
                std::string dist_name;
                core::real_t *d_macro = nullptr;
                const std::uint8_t *d_flags = nullptr;
                core::real_t *d_force = nullptr;
                std::shared_ptr<core::real_t> d_psi;
                std::size_t force_bytes = 0;
                LatticeTag lattice_tag = LatticeTag::D2Q9;
                core::Index N_total = 0;
                backend::DevicePseudopotentialParams params{};
                domain::BlockTransform transform{};
                domain::BlockDomain domain{};
            };
            std::vector<PendingScBlock> pending_sc_blocks;
            // 每块各自上传标志场、建立自己的设备分布副本与扫部；设备组装只有
            // 一个，分布按块顺序追加，索引与布局都由各块自己的尺寸决定。
            for (std::size_t block_ordinal = 0; block_ordinal < sim.blocks.size(); ++block_ordinal)
            {
                ctx.select_block(block_ordinal);

                auto &blk = ctx.block();
                auto &idx_lists = *blk.index_lists;

                // Upload flag field to device (RAII via CudaDeviceBuffer)
                std::size_t flag_bytes =
                    static_cast<std::size_t>(blk.num_nodes()) * sizeof(uint8_t);
                backend::CudaDeviceBuffer flag_buf(blk.flag_field->data(), flag_bytes);
                uint8_t *d_flags = static_cast<uint8_t *>(flag_buf.release());
                blk.d_flags_guard =
                    std::shared_ptr<uint8_t>(d_flags, [](uint8_t *p) { cudaFree(p); });
                OPENCAL_DEBUG("GPU backend: flag field uploaded (", blk.num_nodes(),
                              " nodes of block ", static_cast<long long>(blk.block_id()), ")");

                auto partition = block_ordinal < ctx.pdf_stream_partitions.size()
                                     ? ctx.pdf_stream_partitions[block_ordinal]
                                     : nullptr;

                // Track per-distribution GPU state
                struct GpuDistState
                {
                    core::real_t *d_pdf = nullptr;
                    core::real_t *d_macro = nullptr;
                    core::real_t *d_force = nullptr;
                    std::shared_ptr<void> d_params;
                    std::shared_ptr<uint64_t> d_err_mask;
                    std::shared_ptr<core::Index> d_inner_idx;
                    std::shared_ptr<core::Index> d_outer_idx;
                    const uint8_t *d_flags = nullptr;
                    std::shared_ptr<void> d_links;
                    std::shared_ptr<std::uint8_t> d_inner_fast_mask;
                    std::shared_ptr<core::Index> d_outer_edge_idx;
                    std::shared_ptr<core::Index> d_inner_slow_idx;
                    core::Index outer_edge_count = 0;
                    core::Index inner_slow_count = 0;
                    bool compact_links = false;
                    bool fused_aa = false;
                    std::shared_ptr<std::uint8_t> d_owned;
                    domain::BlockTransform stream_transform{};
                };

                for (int i = 0; i < static_cast<int>(blk.distributions.size()); ++i)
                {
                    auto &d = blk.distributions[i];
                    if (!d.engine)
                        continue;
                    // 分布自己保存碰撞模型名：建 Scheme 与选 GPU 内核必须读同一处，
                    // 否则两边可能对同一个 block 用不同的碰撞类型。
                    const std::string &collision_type = d.collision_type;

                    // 所有碰撞类型现在均通过 combinator 路径支持 GPU；是否建镜像
                    // 与恢复端的判定共用同一个谓词，避免两侧的分布下标错位。
                    if (!backend::collision_has_device_mirror(collision_type))
                    {
                        OPENCAL_INFO("GPU: collision type '", collision_type,
                                     "' not GPU-accelerated; using CPU for '", d.name, "'");
                        continue;
                    }

                    const core::Index N_stride = d.pdf_storage()->padded_nodes();
                    auto nbytes_pdf = static_cast<std::size_t>(N_stride) *
                                      static_cast<std::size_t>(d.pdf_storage()->num_components()) *
                                      sizeof(core::real_t);
                    auto nbytes_macro =
                        static_cast<std::size_t>(d.macro_storage->padded_nodes()) *
                        static_cast<std::size_t>(d.macro_storage->num_components()) *
                        sizeof(core::real_t);

                    // ── Create the DeviceDistribution ──
                    cudaSetDevice(dev.gpu_id);
                    auto d_pdf = DeviceFieldStorage::from_host(*d.pdf_storage(), dev.gpu_id);
                    auto d_macro = DeviceFieldStorage::from_host(*d.macro_storage, dev.gpu_id);
                    backend::DeviceDistribution dd(std::move(d_pdf), std::move(d_macro));
                    if (d.force_storage)
                    {
                        dd.force_storage =
                            DeviceFieldStorage::from_host(*d.force_storage, dev.gpu_id);
                    }
                    dev.distributions.push_back(std::move(dd));

                    // Keep host PDF unpinned until a full-field reader (snapshot
                    // or checkpoint) actually requests it so probe-only GPU runs
                    // avoid locking 1xQxN host memory at startup.
                    dev.pinned_guards.push_back(backend::PinnedMemoryGuard::pin(*d.macro_storage));

                    // ── Auxiliary device buffers ──
                    GpuDistState st;
                    {
                        OPENCAL_CUDA_CHECK(cudaSetDevice(dev.gpu_id),
                                           "compile/cudaSetDevice for error mask");
                        auto &dd = dev.distributions.back();
                        st.d_pdf = dd.pdf_storage.data();
                        st.d_macro = dd.macro_storage.data();
                        st.d_force = dd.force_storage ? dd.force_storage->data() : nullptr;
                        st.d_flags = d_flags;

                        const domain::BlockDomain stream_block = blk.domain();
                        const domain::GridGeometry global_geom(ctx.global_domain);
                        const domain::BlockGeometry blk_geom(stream_block, global_geom);
                        st.stream_transform = blk_geom.transform();

                        // Decide whether this distribution qualifies for the
                        // 1-Pass fused pull AA-pattern kernel (zero LinkTable,
                        // zero separate stream kernels).  The kernel reproduces
                        // the standard single-buffer convention at every step,
                        // so it is the default for BGK on domains whose
                        // boundaries are bounce-back or periodic only, for both
                        // single- and multi-block runs.
                        const bool fused_lattice = (d.lattice_tag == LatticeTag::D2Q9 ||
                                                    d.lattice_tag == LatticeTag::D3Q19 ||
                                                    d.lattice_tag == LatticeTag::D3Q27);
                        bool flags_compatible = (blk.flag_field != nullptr);
                        if (flags_compatible)
                        {
                            const std::uint8_t *flag_data = blk.flag_field->data();
                            const core::Index n_flags = blk.num_nodes();
                            for (core::Index idx = 0; idx < n_flags; ++idx)
                            {
                                const auto fl = static_cast<NodeFlag>(flag_data[idx]);
                                if (fl != NodeFlag::FLUID && fl != NodeFlag::SOLID_BOUNCE_BACK &&
                                    fl != NodeFlag::PERIODIC)
                                {
                                    flags_compatible = false;
                                    break;
                                }
                            }
                        }
                        bool boundaries_compatible = true;
                        if (ctx.prep)
                        {
                            for (const auto &zd : ctx.prep->zones)
                            {
                                if (zd.boundary_kind.empty())
                                    continue;
                                const BoundaryKind kind =
                                    boundaries::parse_boundary_kind(zd.boundary_kind);
                                if (kind != BoundaryKind::BounceBack &&
                                    kind != BoundaryKind::Periodic)
                                {
                                    boundaries_compatible = false;
                                    break;
                                }
                            }
                        }
                        // OPENCAL_GPU_FUSED_AA=0 forces the legacy two-phase
                        // stream+collision pipeline (used by tests that cover
                        // the inner-collision/halo overlap ordering).
                        const char *fused_env = std::getenv("OPENCAL_GPU_FUSED_AA");
                        const bool fused_disabled =
                            (fused_env != nullptr && std::strcmp(fused_env, "0") == 0);
                        st.fused_aa = !fused_disabled && collision_type == "BGK" && fused_lattice &&
                                      boundaries_compatible && flags_compatible &&
                                      st.d_flags != nullptr;

                        if (st.fused_aa)
                        {
                            // Owned-node bitmap: halo nodes are filled by the
                            // standard halo exchange and must not be collided.
                            std::vector<std::uint8_t> owned(
                                static_cast<std::size_t>(blk.num_nodes()), 0);
                            blk_geom.for_each_inner_cell(
                                [&](const core::LatticeIndex &, const core::LatticeIndex &,
                                    core::Index idx) { owned[static_cast<std::size_t>(idx)] = 1; });
                            bool all_owned = true;
                            for (const std::uint8_t v : owned)
                                if (v == 0)
                                {
                                    all_owned = false;
                                    break;
                                }
                            if (!all_owned)
                            {
                                backend::CudaDeviceBuffer owned_buf(owned.data(), owned.size());
                                st.d_owned = std::shared_ptr<std::uint8_t>(
                                    static_cast<std::uint8_t *>(owned_buf.release()),
                                    [](std::uint8_t *p) { cudaFree(p); });
                            }
                            OPENCAL_INFO("GPU backend: '", d.name,
                                         "' uses 1-Pass fused pull AA-pattern (0 B/cell "
                                         "LinkTable)");
                        }
                        else
                        {
                            // Precompute 1-byte interior fast mask (implicit structured
                            // offsets, zero LinkTable reads in phase 0) and compact
                            // sparse edge lists (eliminates full-grid LinkTable VRAM on
                            // split-phase GPU streaming).
                            ASSERT_ENSURE(d.link_table != nullptr, ConfigValidationFailed,
                                          "Execution.Backend",
                                          "distribution '" + d.name +
                                              "' has no link table for GPU streaming");
                            const core::Index node_count = d.link_table->node_count();
                            const std::ptrdiff_t nx_s =
                                static_cast<std::ptrdiff_t>(st.stream_transform.nx);
                            const std::ptrdiff_t ny_s =
                                static_cast<std::ptrdiff_t>(st.stream_transform.ny);
                            const bool use_compact = (partition != nullptr);
                            st.compact_links = use_compact;

                            auto classify_stream = [&](auto lattice_tag_type)
                            {
                                using L = decltype(lattice_tag_type);
                                constexpr int Q = L::Q;
                                constexpr int D = L::D;
                                std::vector<std::uint8_t> fast_mask(
                                    static_cast<std::size_t>(node_count), 0);
                                std::vector<core::Index> inner_slow;
                                std::vector<core::Index> outer_edges;
                                for (core::Index node = 0; node < node_count; ++node)
                                {
                                    const auto &entry = d.link_table->entry<Q>(node);
                                    bool all_fast_inner = true;
                                    bool has_inner_swap = false;
                                    bool has_outer_edge = false;
                                    for (int q = 1; q < Q; ++q)
                                    {
                                        const int r = L::opp_at(q);
                                        if (q >= r)
                                            continue;
                                        const auto cl =
                                            static_cast<domain::LinkClosure>(entry.closure[q]);
                                        if (cl == domain::LinkClosure::Closed)
                                        {
                                            all_fast_inner = false;
                                            continue;
                                        }
                                        if (cl == domain::LinkClosure::InnerSwap)
                                        {
                                            has_inner_swap = true;
                                            const std::ptrdiff_t linear =
                                                static_cast<std::ptrdiff_t>(L::c_at(q, 0)) +
                                                nx_s *
                                                    (static_cast<std::ptrdiff_t>(L::c_at(q, 1)) +
                                                     ny_s * (D >= 3 ? static_cast<std::ptrdiff_t>(
                                                                          L::c_at(q, 2))
                                                                    : 0));
                                            const std::ptrdiff_t expected =
                                                static_cast<std::ptrdiff_t>(node) + linear;
                                            if (expected !=
                                                static_cast<std::ptrdiff_t>(entry.neighbor[q]))
                                                all_fast_inner = false;
                                        }
                                        else
                                        {
                                            all_fast_inner = false;
                                            has_outer_edge = true;
                                        }
                                    }
                                    if (all_fast_inner)
                                        fast_mask[static_cast<std::size_t>(node)] = 1;
                                    else if (has_inner_swap)
                                        inner_slow.push_back(node);
                                    if (has_outer_edge)
                                        outer_edges.push_back(node);
                                }

                                if (node_count > 0)
                                {
                                    backend::CudaDeviceBuffer mask_buf(fast_mask.data(),
                                                                       fast_mask.size());
                                    st.d_inner_fast_mask = std::shared_ptr<std::uint8_t>(
                                        static_cast<std::uint8_t *>(mask_buf.release()),
                                        [](std::uint8_t *p) { cudaFree(p); });
                                }
                                st.inner_slow_count = static_cast<core::Index>(inner_slow.size());
                                if (!inner_slow.empty() && use_compact)
                                {
                                    backend::CudaDeviceBuffer slow_buf(
                                        inner_slow.data(), inner_slow.size() * sizeof(core::Index));
                                    st.d_inner_slow_idx = std::shared_ptr<core::Index>(
                                        static_cast<core::Index *>(slow_buf.release()),
                                        [](core::Index *p) { cudaFree(p); });
                                }
                                st.outer_edge_count = static_cast<core::Index>(outer_edges.size());
                                if (!outer_edges.empty())
                                {
                                    backend::CudaDeviceBuffer edge_buf(outer_edges.data(),
                                                                       outer_edges.size() *
                                                                           sizeof(core::Index));
                                    st.d_outer_edge_idx = std::shared_ptr<core::Index>(
                                        static_cast<core::Index *>(edge_buf.release()),
                                        [](core::Index *p) { cudaFree(p); });
                                }

                                if (use_compact)
                                {
                                    const std::size_t compact_count =
                                        inner_slow.size() + outer_edges.size();
                                    if (compact_count > 0)
                                    {
                                        std::vector<domain::LinkTableEntry<Q>> compact_links;
                                        compact_links.reserve(compact_count);
                                        for (core::Index node : inner_slow)
                                            compact_links.push_back(d.link_table->entry<Q>(node));
                                        for (core::Index node : outer_edges)
                                            compact_links.push_back(d.link_table->entry<Q>(node));
                                        const std::size_t compact_bytes =
                                            compact_links.size() *
                                            sizeof(domain::LinkTableEntry<Q>);
                                        backend::CudaDeviceBuffer link_buf(compact_links.data(),
                                                                           compact_bytes);
                                        st.d_links = std::shared_ptr<void>(
                                            link_buf.release(), [](void *p) { cudaFree(p); });
                                    }
                                    OPENCAL_INFO("GPU backend: '", d.name,
                                                 "' compact LinkTable entries=", compact_count, "/",
                                                 node_count, " (saved ",
                                                 node_count > 0
                                                     ? (100.0 * (1.0 - double(compact_count) /
                                                                           double(node_count)))
                                                     : 0.0,
                                                 "%)");
                                }
                                else
                                {
                                    const std::size_t link_bytes =
                                        static_cast<std::size_t>(node_count) *
                                        d.link_table->entry_size();
                                    backend::CudaDeviceBuffer link_buf(d.link_table->data(),
                                                                       link_bytes);
                                    st.d_links = std::shared_ptr<void>(
                                        link_buf.release(), [](void *p) { cudaFree(p); });
                                }
                            };

                            switch (d.lattice_tag)
                            {
                            case LatticeTag::D2Q5:
                                classify_stream(core::lattice::D2Q5{});
                                break;
                            case LatticeTag::D3Q7:
                                classify_stream(core::lattice::D3Q7{});
                                break;
                            case LatticeTag::D2Q9:
                                classify_stream(core::lattice::D2Q9{});
                                break;
                            case LatticeTag::D3Q19:
                                classify_stream(core::lattice::D3Q19{});
                                break;
                            case LatticeTag::D3Q27:
                                classify_stream(core::lattice::D3Q27{});
                                break;
                            default:
                                break;
                            }
                        }

                        // Collision parameters
                        st.d_params = make_collision_params_device(collision_type, d, s);

                        // Per-device error mask
                        uint64_t *d_err_raw = nullptr;
                        OPENCAL_CUDA_CHECK(cudaMalloc(&d_err_raw, sizeof(uint64_t)),
                                           "compile/cudaMalloc d_err_raw");
                        OPENCAL_CUDA_CHECK(cudaMemset(d_err_raw, 0, sizeof(uint64_t)),
                                           "compile/cudaMemset d_err_raw");
                        st.d_err_mask =
                            std::shared_ptr<uint64_t>(d_err_raw, [](uint64_t *p) { cudaFree(p); });
                        dev.distributions.back().error_mask = st.d_err_mask;

                        // Inner (deep) node index list: collides before the halo wait.
                        auto inner_nodes =
                            partition
                                ? core::span<const core::Index>(partition->deep_inner_nodes.data(),
                                                                partition->deep_inner_nodes.size())
                                : idx_lists.inner_nodes();
                        core::Index N_inner = static_cast<core::Index>(inner_nodes.size());
                        core::Index *d_indices = nullptr;
                        OPENCAL_DEBUG("GPU backend: uploading ", N_inner,
                                      " inner node indices to GPU ", dev.gpu_id);
                        OPENCAL_CUDA_CHECK(cudaMalloc(&d_indices, N_inner * sizeof(core::Index)),
                                           "compile/cudaMalloc d_indices");
                        if (N_inner > 0)
                            OPENCAL_CUDA_CHECK(cudaMemcpy(d_indices, inner_nodes.data(),
                                                          N_inner * sizeof(core::Index),
                                                          cudaMemcpyHostToDevice),
                                               "compile/cudaMemcpy d_indices");
                        st.d_inner_idx = std::shared_ptr<core::Index>(d_indices, [](core::Index *p)
                                                                      { cudaFree(p); });

                        // Late node index list: deferred inner plus outer fluid nodes.
                        auto outer_nodes =
                            partition ? core::span<const core::Index>(partition->late_nodes.data(),
                                                                      partition->late_nodes.size())
                                      : idx_lists.outer_nodes();
                        core::Index N_outer = static_cast<core::Index>(outer_nodes.size());
                        if (N_outer > 0)
                        {
                            core::Index *d_outer = nullptr;
                            OPENCAL_CUDA_CHECK(cudaMalloc(&d_outer, N_outer * sizeof(core::Index)),
                                               "compile/cudaMalloc d_outer_idx");
                            OPENCAL_CUDA_CHECK(cudaMemcpy(d_outer, outer_nodes.data(),
                                                          N_outer * sizeof(core::Index),
                                                          cudaMemcpyHostToDevice),
                                               "compile/cudaMemcpy d_outer_idx");
                            st.d_outer_idx = std::shared_ptr<core::Index>(
                                d_outer, [](core::Index *p) { cudaFree(p); });
                        }
                    }

                    // Host-side references
                    auto h_pdf = d.pdf_storage();
                    auto h_macro = d.macro_storage;
                    auto h_force = d.force_storage;
                    auto lattice_tag = d.lattice_tag;
                    auto collision = collision_type;
                    std::size_t sz_pdf = nbytes_pdf;
                    std::size_t sz_macro = nbytes_macro;
                    core::Index N_total = blk.num_nodes();
                    auto inner_nodes =
                        partition
                            ? core::span<const core::Index>(partition->deep_inner_nodes.data(),
                                                            partition->deep_inner_nodes.size())
                            : idx_lists.inner_nodes();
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
                        gpu_sweep->set_param_uploader(
                            [&d, d_params_shared, &s, coll_type, lt]()
                            {
                                reupload_collision_params(coll_type, d, s, lt,
                                                          d_params_shared.get());
                            });
                    }

                    // ── Create per-distribution GpuBoundarySweep ──
                    auto gpu_boundary_sweep = std::make_shared<backend::GpuBoundarySweep>();
                    gpu_boundary_sweep->set_fused_aa(st.fused_aa);
                    ctx.gpu_boundary_sweeps.push_back(gpu_boundary_sweep);

                    {
                        GpuBoundaryDispatch boundary_dispatch;
                        boundary_dispatch.lattice_tag = lattice_tag;
                        boundary_dispatch.d_pdf = st.d_pdf;
                        boundary_dispatch.d_macro = st.d_macro;
                        boundary_dispatch.d_flags_ptr = st.d_flags;
                        boundary_dispatch.N_total = N_stride;
                        boundary_dispatch.block = block_ordinal;
                        ctx.gpu_boundary_dispatches.push_back(boundary_dispatch);
                    }

                    // ── Register GPU launchers ──
                    std::size_t force_bytes_gpu = 0;
                    if (st.d_force && h_force)
                        force_bytes_gpu = static_cast<std::size_t>(h_force->padded_nodes()) *
                                          static_cast<std::size_t>(h_force->num_components()) *
                                          sizeof(core::real_t);

                    // Wire GPU Shan-Chen two-pass PreCollision sweep when the
                    // model declares a PseudopotentialCoupling for this dist.
                    bool has_gpu_pre_collision_force = false;
                    for (const auto &cspec : ctx.model.coupling_specs())
                    {
                        const auto *sc = std::get_if<PseudopotentialCoupling>(&cspec);
                        if (!sc || sc->target != i)
                            continue;
                        ASSERT_ENSURE(st.d_force != nullptr, ConfigValidationFailed,
                                      "Physics.Coupling",
                                      "GPU Pseudopotential target '" + d.name +
                                          "' has no device force field");
                        ASSERT_ENSURE(lattice_tag == LatticeTag::D2Q9 ||
                                          lattice_tag == LatticeTag::D3Q19 ||
                                          lattice_tag == LatticeTag::D3Q27,
                                      ConfigValidationFailed, "Physics.Coupling",
                                      "GPU Pseudopotential supports D2Q9, D3Q19, and D3Q27");

                        core::real_t *d_psi_raw = nullptr;
                        const std::size_t psi_bytes =
                            static_cast<std::size_t>(N_total) * sizeof(core::real_t);
                        OPENCAL_CUDA_CHECK(cudaMalloc(&d_psi_raw, psi_bytes),
                                           "shan_chen/cudaMalloc d_psi");
                        OPENCAL_CUDA_CHECK(cudaMemset(d_psi_raw, 0, psi_bytes),
                                           "shan_chen/cudaMemset d_psi");
                        auto d_psi = std::shared_ptr<core::real_t>(d_psi_raw, [](core::real_t *p)
                                                                   { cudaFree(p); });

                        backend::DevicePseudopotentialParams sc_params{};
                        sc_params.G = static_cast<core::real_t>(sc->G);
                        sc_params.wall_psi = static_cast<core::real_t>(sc->wall_psi);
                        sc_params.gravity = static_cast<core::real_t>(sc->gravity);
                        sc_params.gravity_dir = 1; // matches CPU apply_pseudopotential
                        sc_params.force_stride = h_force ? h_force->padded_nodes() : N_stride;

                        PendingScBlock entry;
                        entry.block_ordinal = block_ordinal;
                        entry.dist_index = i;
                        entry.dist_name = d.name;
                        entry.d_macro = st.d_macro;
                        entry.d_flags = st.d_flags;
                        entry.d_force = st.d_force;
                        entry.d_psi = std::move(d_psi);
                        entry.force_bytes = force_bytes_gpu;
                        entry.lattice_tag = lattice_tag;
                        entry.N_total = N_total;
                        entry.params = sc_params;
                        entry.transform = st.stream_transform;
                        entry.domain = blk.domain();
                        pending_sc_blocks.push_back(std::move(entry));
                        has_gpu_pre_collision_force = true;
                    }

                    core::Index N_outer = static_cast<core::Index>(
                        partition ? partition->late_nodes.size() : idx_lists.outer_nodes().size());

                    // 单缓冲 AA：流式与碰撞分阶段，与宿主同序。Fused AA 模式
                    // 直接跳过两个 stream 扫部，单趟完成 Even/Odd 流式+碰撞。
                    if (!st.fused_aa)
                    {
                        backend::GpuStreamConfig stream_cfg;
                        stream_cfg.link_table = st.d_links.get();
                        stream_cfg.inner_fast_mask = st.d_inner_fast_mask.get();
                        stream_cfg.outer_edge_indices = st.d_outer_edge_idx.get();
                        stream_cfg.outer_edge_count = st.outer_edge_count;
                        stream_cfg.inner_slow_indices = st.d_inner_slow_idx.get();
                        stream_cfg.inner_slow_count = st.inner_slow_count;
                        stream_cfg.transform = st.stream_transform;
                        stream_cfg.split_phases = partition != nullptr;
                        stream_cfg.compact_links = st.compact_links;
                        stream_cfg.pdf_stride = N_stride;

                        auto gpu_stream_inner = std::make_shared<backend::GpuStreamingSweep>();
                        gpu_stream_inner->set_launcher(
                            [d_pdf = st.d_pdf, N_total, stream_cfg, lattice_tag,
                             keep_links = st.d_links, keep_mask = st.d_inner_fast_mask,
                             keep_slow = st.d_inner_slow_idx,
                             keep_edges = st.d_outer_edge_idx](int parity, void *st_void)
                            {
                                (void)keep_links;
                                (void)keep_mask;
                                (void)keep_slow;
                                (void)keep_edges;
                                backend::launch_gpu_stream(
                                    lattice_tag, d_pdf, N_total, stream_cfg, parity,
                                    /*stream_phase=*/0, static_cast<cudaStream_t>(st_void));
                            },
                            static_cast<void *>(dev.compute_stream));
                        register_pdf_sweep(ctx, SweepPhase::InnerCollision, gpu_stream_inner,
                                           "gpu_stream_inner");

                        auto gpu_stream_outer = std::make_shared<backend::GpuStreamingSweep>();
                        gpu_stream_outer->set_launcher(
                            [d_pdf = st.d_pdf, N_total, stream_cfg, lattice_tag,
                             keep_links = st.d_links, keep_mask = st.d_inner_fast_mask,
                             keep_slow = st.d_inner_slow_idx,
                             keep_edges = st.d_outer_edge_idx](int parity, void *st_void)
                            {
                                (void)keep_links;
                                (void)keep_mask;
                                (void)keep_slow;
                                (void)keep_edges;
                                backend::launch_gpu_stream(
                                    lattice_tag, d_pdf, N_total, stream_cfg, parity,
                                    /*stream_phase=*/1, static_cast<cudaStream_t>(st_void));
                            },
                            static_cast<void *>(dev.compute_stream));
                        register_pdf_sweep(ctx, SweepPhase::OuterCollision, gpu_stream_outer,
                                           "gpu_stream_outer");
                    }

                    // Pinned host mirror + event so stability readbacks avoid full
                    // stream syncs and are completely skipped between check intervals.
                    struct StabilityReadbackState
                    {
                        uint64_t *host_mask = nullptr;
                        cudaEvent_t event = nullptr;
                        core::Index interval = 1;
                        core::Index steps_in_window = 0;
                        bool in_flight = false;

                        StabilityReadbackState(core::Index check_interval)
                            : interval(check_interval > 1 ? check_interval : 1)
                        {
                            cudaHostAlloc(reinterpret_cast<void **>(&host_mask), sizeof(uint64_t),
                                          cudaHostAllocDefault);
                            if (host_mask)
                                *host_mask = 0;
                            cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
                        }

                        ~StabilityReadbackState()
                        {
                            if (event)
                                cudaEventDestroy(event);
                            if (host_mask)
                                cudaFreeHost(host_mask);
                        }
                    };
                    auto stability_state = std::make_shared<StabilityReadbackState>(
                        s.stability_check_interval > 1
                            ? static_cast<core::Index>(s.stability_check_interval)
                            : core::Index(1));

                    // Only the last kernel launched in a step checks the accumulated
                    // error mask, and only when the check interval elapses.
                    auto attach_launchers = [&](backend::GpuCollisionSweep &sweep,
                                                bool use_inner_list, bool reset_buffers,
                                                bool report)
                    {
                        const core::Index count = use_inner_list ? N_inner : N_outer;
                        // 设备 mask 的宿主镜像：scheme 在 Swap 阶段读它决定是否提交这一步。
                        auto err_slot = sweep.error_slot();
                        auto idx_list = use_inner_list ? st.d_inner_idx : st.d_outer_idx;

                        auto launcher =
                            [d_pdf = st.d_pdf, d_macro = st.d_macro, d_force_default = st.d_force,
                             d_params = st.d_params, d_err_mask = st.d_err_mask,
                             d_flags = st.d_flags, idx_list, count, lattice_tag, collision,
                             N_stride, force_bytes_gpu, reset_buffers, report, err_slot,
                             stability_state, fused_aa = st.fused_aa, d_owned = st.d_owned,
                             has_gpu_pre_collision_force, force_slot_ptr = &d.device_force_storage,
                             pre_force_flag_ptr = &d.device_force_pre_populated,
                             stream_transform = st.stream_transform](int parity, void *st_void)
                        {
                            cudaStream_t stream = static_cast<cudaStream_t>(st_void);
                            core::real_t *d_force = d_force_default;
                            std::size_t force_bytes = force_bytes_gpu;
                            // The force buffer may be bound after compile (e.g. by
                            // the immersed-body IBM sweep), so read the slot through
                            // its stable address instead of copying it at capture.
                            if (force_slot_ptr != nullptr && *force_slot_ptr)
                            {
                                d_force = (*force_slot_ptr)->data();
                                force_bytes =
                                    static_cast<std::size_t>((*force_slot_ptr)->num_nodes()) *
                                    static_cast<std::size_t>((*force_slot_ptr)->num_components()) *
                                    sizeof(core::real_t);
                            }
                            const bool keep_force = has_gpu_pre_collision_force ||
                                                    (pre_force_flag_ptr != nullptr &&
                                                     *pre_force_flag_ptr && **pre_force_flag_ptr);

                            if (reset_buffers)
                            {
                                // Do not wipe d_force when a GPU PreCollision
                                // sweep (e.g. Shan-Chen or the immersed-body IBM)
                                // already populated it.
                                if (!keep_force && d_force && force_bytes > 0)
                                    cudaMemsetAsync(d_force, 0, force_bytes, stream);
                                if (stability_state->steps_in_window == 0)
                                    cudaMemsetAsync(d_err_mask.get(), 0, sizeof(uint64_t), stream);
                                *err_slot = 0;
                            }

                            if (fused_aa)
                            {
                                backend::launch_gpu_fused_aa_bgk(
                                    lattice_tag, d_pdf, d_macro, d_flags, d_owned.get(), d_force,
                                    d_params.get(), d_err_mask.get(), stream_transform, N_stride,
                                    parity, stream);
                            }
                            else
                            {
                                backend::launch_gpu_collision(lattice_tag, collision, d_pdf,
                                                              d_macro, d_force, d_params.get(),
                                                              d_err_mask.get(), idx_list.get(),
                                                              count, N_stride, parity, stream);
                            }
                            if (!report)
                                return;

                            // Non-blocking poll for any completed prior async readback.
                            if (stability_state->in_flight && stability_state->event &&
                                cudaEventQuery(stability_state->event) == cudaSuccess)
                            {
                                stability_state->in_flight = false;
                                const uint64_t host_err = *stability_state->host_mask;
                                if (host_err)
                                {
                                    *err_slot = host_err;
                                    OPENCAL_ERROR("GPU stability violation at parity ", parity,
                                                  ": mask=", host_err);
                                }
                            }

                            ++stability_state->steps_in_window;
                            if (stability_state->steps_in_window < stability_state->interval)
                                return;

                            stability_state->steps_in_window = 0;
                            if (!stability_state->host_mask || !stability_state->event)
                                return;

                            // Wait before overwriting host_mask if a previous readback
                            // is still pending.
                            if (stability_state->in_flight)
                            {
                                cudaError_t prev_sync =
                                    cudaEventSynchronize(stability_state->event);
                                stability_state->in_flight = false;
                                if (prev_sync != cudaSuccess)
                                {
                                    OPENCAL_ERROR("GPU stability event sync failed: ",
                                                  cudaGetErrorString(prev_sync));
                                    return;
                                }
                                const uint64_t prev_err = *stability_state->host_mask;
                                if (prev_err)
                                {
                                    *err_slot = prev_err;
                                    OPENCAL_ERROR("GPU stability violation at parity ", parity,
                                                  ": mask=", prev_err);
                                    return;
                                }
                            }

                            cudaError_t copy_err =
                                cudaMemcpyAsync(stability_state->host_mask, d_err_mask.get(),
                                                sizeof(uint64_t), cudaMemcpyDeviceToHost, stream);
                            if (copy_err != cudaSuccess)
                            {
                                OPENCAL_ERROR("GPU stability copy failed: ",
                                              cudaGetErrorString(copy_err));
                                return;
                            }
                            cudaEventRecord(stability_state->event, stream);

                            // Defer consumption by one window when interval > 1 so the
                            // check step does not stall the host; interval == 1 stays
                            // synchronous for immediate abort semantics.
                            if (stability_state->interval > 1)
                            {
                                stability_state->in_flight = true;
                                return;
                            }

                            cudaError_t sync_err = cudaEventSynchronize(stability_state->event);
                            if (sync_err != cudaSuccess)
                            {
                                OPENCAL_ERROR("GPU stability event sync failed: ",
                                              cudaGetErrorString(sync_err));
                                return;
                            }

                            const uint64_t host_err = *stability_state->host_mask;
                            *err_slot = host_err;
                            if (host_err)
                            {
                                OPENCAL_ERROR("GPU stability violation at parity ", parity,
                                              ": mask=", host_err);
                            }
                        };

                        sweep.set_launcher(std::move(launcher),
                                           static_cast<void *>(dev.compute_stream));
                    };

                    if (st.fused_aa)
                    {
                        attach_launchers(*gpu_sweep, /*use_inner_list=*/false,
                                         /*reset_buffers=*/true, /*report=*/true);
                        register_pdf_sweep(ctx, SweepPhase::OuterCollision, gpu_sweep,
                                           "gpu_fused_aa");
                        OPENCAL_INFO("GPU fused AA sweep '", d.name,
                                     "': lattice=", lattice_name(lattice_tag),
                                     " N_total=", static_cast<long long>(N_total));
                    }
                    else if (N_inner > 0)
                    {
                        attach_launchers(*gpu_sweep, true,
                                         /*reset_buffers=*/true, /*report=*/N_outer == 0);
                        register_pdf_sweep(ctx, SweepPhase::InnerCollision, gpu_sweep,
                                           "gpu_collision");
                    }

                    // ── 外侧节点：独立的扫部，在边界之后运行 ──
                    if (!st.fused_aa && N_outer > 0)
                    {
                        if (N_inner == 0)
                        {
                            // 没有内点扫部时把外侧碰撞挂到同一个扫部对象上：观测器
                            // 的 D2H 脏标记只跟踪 ctx.gpu_collision_sweeps 里的对象，
                            // 另建对象会让宏观场永远不被取回。
                            attach_launchers(*gpu_sweep, false,
                                             /*reset_buffers=*/true, /*report=*/true);
                            register_pdf_sweep(ctx, SweepPhase::OuterCollision, gpu_sweep,
                                               "gpu_collision_outer");
                        }
                        else
                        {
                            auto gpu_outer_sweep = std::make_shared<backend::GpuCollisionSweep>();
                            gpu_outer_sweep->set_scheme(d.engine);
                            {
                                auto coll_type = collision_type;
                                auto d_params_shared = st.d_params;
                                gpu_outer_sweep->set_param_uploader(
                                    [&d, d_params_shared, &s, coll_type, lt = d.lattice_tag]()
                                    {
                                        reupload_collision_params(coll_type, d, s, lt,
                                                                  d_params_shared.get());
                                    });
                            }
                            attach_launchers(*gpu_outer_sweep, false,
                                             /*reset_buffers=*/false, /*report=*/true);
                            register_pdf_sweep(ctx, SweepPhase::OuterCollision, gpu_outer_sweep,
                                               "gpu_collision_outer");
                        }
                        OPENCAL_INFO("GPU sweep '", d.name,
                                     "': lattice=", lattice_name(lattice_tag),
                                     " N_inner=", static_cast<long long>(N_inner),
                                     " N_outer=", static_cast<long long>(N_outer));
                    }
                    else
                    {
                        OPENCAL_INFO("GPU sweep '", d.name,
                                     "': lattice=", lattice_name(lattice_tag),
                                     " N_inner=", static_cast<long long>(N_inner));
                    }

                    // ── D2H fetch callbacks ──
                    {
                        auto &fp = gpu_sweep->fetch_policy();
                        fp.block_ordinal = block_ordinal;
                        fp.distribution = static_cast<std::size_t>(i);
                        auto stream0 = dev.compute_stream;
                        const core::Index macro_stride = h_macro->padded_nodes();

                        fp.fetch_macro = [d_macro = st.d_macro, h_macro, sz_macro, stream0]()
                        {
                            cudaMemcpyAsync(h_macro->data(), d_macro, sz_macro,
                                            cudaMemcpyDeviceToHost, stream0);
                            cudaStreamSynchronize(stream0);
                        };

                        fp.fetch_macro_nodes = [d_macro = st.d_macro, h_macro, macro_stride,
                                                stream0](core::span<const core::Index> nodes)
                        {
                            if (nodes.empty())
                                return;
                            core::real_t *host_base = h_macro->data();
                            const int components = static_cast<int>(h_macro->num_components());
                            for (int c = 0; c < components; ++c)
                            {
                                const core::Index base_offset =
                                    static_cast<core::Index>(c) * macro_stride;
                                for (core::Index node : nodes)
                                {
                                    if (node >= macro_stride)
                                        continue;
                                    const core::Index offset = base_offset + node;
                                    cudaMemcpyAsync(host_base + offset, d_macro + offset,
                                                    sizeof(core::real_t), cudaMemcpyDeviceToHost,
                                                    stream0);
                                }
                            }
                            cudaStreamSynchronize(stream0);
                        };

                        fp.fetch_macro_range = [d_macro = st.d_macro, h_macro, macro_stride,
                                                stream0](core::Index begin, core::Index end)
                        {
                            if (begin >= end || begin >= macro_stride)
                                return;
                            const core::Index finish = std::min(end, macro_stride);
                            const std::size_t bytes =
                                static_cast<std::size_t>(finish - begin) * sizeof(core::real_t);
                            core::real_t *host_base = h_macro->data();
                            const int components = static_cast<int>(h_macro->num_components());
                            for (int c = 0; c < components; ++c)
                            {
                                const core::Index offset =
                                    static_cast<core::Index>(c) * macro_stride + begin;
                                cudaMemcpyAsync(host_base + offset, d_macro + offset, bytes,
                                                cudaMemcpyDeviceToHost, stream0);
                            }
                            cudaStreamSynchronize(stream0);
                        };

                        fp.fetch_pdf = [d_pdf = st.d_pdf, h_pdf, sz_pdf, stream0]()
                        {
                            cudaMemcpyAsync(h_pdf->data(), d_pdf, sz_pdf, cudaMemcpyDeviceToHost,
                                            stream0);
                            cudaStreamSynchronize(stream0);
                        };
                    }

                    // 设备侧 halo 交换的绑定：交换直接读设备上的分布函数，宿主副本在
                    // 两步之间是过期的（只在观测/断点时 D2H 下来）。
                    pipeline::pdf::GpuHaloBinding binding;
                    binding.dist = &d;
                    binding.device_id = dev.gpu_id;
                    binding.stream = dev.compute_stream;
                    binding.halo = dev.halo_stream;
                    binding.d_pdf = st.d_pdf;
                    binding.d_macro = st.d_macro;
                    binding.num_nodes = N_stride;
                    binding.q = d.q();
                    binding.fused_aa = st.fused_aa;
                    ctx.gpu_halo_bindings.push_back(binding);
                }
            }

            // Finalize GPU Shan-Chen two-pass sweeps.  Pass 1 for every block is
            // followed by a scalar d_psi halo exchange through the shared
            // BlockHaloEngine (same-rank local patches copy in memory, cross-rank
            // patches go through the MPI transport) and then Pass 2.
            if (!pending_sc_blocks.empty())
            {
                std::shared_ptr<communication::BlockHaloEngine> psi_engine;
                const bool needs_exchange = pending_sc_blocks.size() > 1 || sim.blocks.size() > 1 ||
                                            communication::MpiGuard::instance().size() > 1;
                if (needs_exchange)
                {
                    ASSERT_ENSURE(ctx.local_domain.blocks.size() == sim.blocks.size(),
                                  ConfigValidationFailed, "Physics.Coupling",
                                  "GPU Pseudopotential psi halo requires per-block decomposition "
                                  "metadata (block count mismatch)");
                    std::vector<std::vector<std::unique_ptr<communication::IHaloCodec>>> codecs(
                        sim.blocks.size());
                    std::vector<std::size_t> codecs_per_block(sim.blocks.size(), 0);
                    for (const auto &entry : pending_sc_blocks)
                    {
                        codecs[entry.block_ordinal].push_back(
                            std::make_unique<PsiHaloCodec>(entry.d_psi.get(), dev.compute_stream));
                        ++codecs_per_block[entry.block_ordinal];
                    }
                    for (std::size_t b = 0; b < sim.blocks.size(); ++b)
                        ASSERT_ENSURE(codecs_per_block[b] > 0, ConfigValidationFailed,
                                      "Physics.Coupling",
                                      "GPU Pseudopotential must target a distribution in every "
                                      "block so the psi halo exchange stays symmetric");

                    psi_engine = std::make_shared<communication::BlockHaloEngine>();
                    std::string local_error;
                    try
                    {
                        auto plan =
                            communication::BlockHaloPlan::from_block_infos(ctx.local_domain.blocks);
                        auto transport = communication::create_transport(ctx.local_domain.blocks);
                        psi_engine->init(std::move(plan), std::move(transport), std::move(codecs),
                                         "GpuShanChenPsi");
                    }
                    catch (const std::exception &error)
                    {
                        local_error = error.what();
                    }
                    if (communication::MpiGuard::instance().enabled())
                    {
                        const bool all_ok = communication::global_land(local_error.empty());
                        if (!all_ok)
                            throw ConfigValidationFailed(
                                "GpuShanChenPsi", local_error.empty()
                                                      ? "psi halo plan rejected on another rank"
                                                      : local_error);
                    }
                    else if (!local_error.empty())
                    {
                        throw ConfigValidationFailed("GpuShanChenPsi", local_error);
                    }
                    psi_engine->verify_symmetry();
                }

                // Register Pass 1 + psi halo sync + Pass 2 in block order per
                // block's sweep scheduler.
                for (std::size_t k = 0; k < pending_sc_blocks.size(); ++k)
                {
                    const auto &entry = pending_sc_blocks[k];
                    ctx.select_block(entry.block_ordinal);
                    auto pass1_sweep = std::make_shared<backend::GpuStreamingSweep>();
                    pass1_sweep->set_launcher(
                        [blocks = pending_sc_blocks, psi_engine, k](int /*parity*/, void *st_void)
                        {
                            cudaStream_t stream = static_cast<cudaStream_t>(st_void);
                            if (k == 0)
                            {
                                // Launch Pass 1 for all blocks before the halo exchange.
                                for (const auto &b : blocks)
                                {
                                    backend::launch_sc_compute_psi_by_eos(
                                        backend::ScEosKind::ShanChen, b.d_macro, b.d_flags,
                                        b.d_psi.get(), b.N_total, b.params.G, b.params.wall_psi,
                                        stream);
                                }
                                // Scalar psi halo exchange: same-rank patches copy
                                // locally, cross-rank patches use the MPI transport.
                                if (psi_engine)
                                {
                                    psi_engine->begin(0, /*allow_device_transfer=*/false);
                                    psi_engine->end(/*synchronize_local_copies=*/true);
                                }
                            }
                            const auto &b = blocks[k];
                            if (b.force_bytes > 0)
                                cudaMemsetAsync(b.d_force, 0, b.force_bytes, stream);
                            backend::launch_sc_force_by_tag(b.lattice_tag, b.d_macro, b.d_flags,
                                                            b.d_psi.get(), b.d_force, b.N_total,
                                                            b.params, b.transform, stream);
                        },
                        static_cast<void *>(dev.compute_stream));
                    register_pdf_sweep(ctx, SweepPhase::PreCollision, pass1_sweep,
                                       "gpu_shan_chen_force");
                }
                OPENCAL_INFO("GPU Shan-Chen two-pass PreCollision wired for ",
                             pending_sc_blocks.size(),
                             " block(s), psi halo exchange=", psi_engine ? "on" : "off");
            }
            ctx.select_block(0);

            OPENCAL_INFO_ALL("GPU sweeps initialized on device ", gpu_id);

            // Backend: Cuda 却没有一个分布落到设备上，说明碰撞类型或配置不支持，
            // 此时静默跑 CPU 会让用户以为在跑 GPU。宁可在这里失败。
            ASSERT_ENSURE(!ctx.gpu_collision_sweeps.empty(), ConfigValidationFailed,
                          "Execution.Backend",
                          "Backend: Cuda produced no device collision sweep; "
                          "check the collision model and the distribution list");

            // ── Flush device operations ──
            {
                cudaError_t sync_err = cudaDeviceSynchronize();
                if (sync_err != cudaSuccess)
                {
                    OPENCAL_ERROR("cudaDeviceSynchronize after GPU compile failed: ",
                                  cudaGetErrorString(sync_err));
                }
            }

            // ── Pre-observer D2H trigger ──
            OPENCAL_TRACE("GPU: registering pre-observer D2H callback with ",
                          ctx.gpu_collision_sweeps.size(), " GPU collision sweep(s)");
            sim.driver->set_pre_observer_callback(
                [gpu_collision_sweeps = ctx.gpu_collision_sweeps]()
                {
                    bool any_dirty = false;
                    bool any_fetched = false;
                    int sweep_idx = 0;
                    for (auto &sw : gpu_collision_sweeps)
                    {
                        if (!sw)
                        {
                            ++sweep_idx;
                            continue;
                        }
                        auto &fp = sw->fetch_policy();
                        if (fp.is_field_dirty(backend::kGpuFieldMacro))
                            any_dirty = true;
                        bool fetched = fp.fetch_macro_if_needed();
                        if (fetched)
                            any_fetched = true;
                        ++sweep_idx;
                    }
                    OPENCAL_TRACE("GPU: pre-observer D2H — macros_dirty=", any_dirty,
                                  " fetched=", any_fetched);
                });

            sim.driver->set_partial_macro_fetch_callback(
                [gpu_collision_sweeps =
                     ctx.gpu_collision_sweeps](core::span<const core::SamplingRequest> requests)
                {
                    for (const auto &request : requests)
                    {
                        if (request.kind == core::SamplingKind::Box)
                        {
                            for (auto &sw : gpu_collision_sweeps)
                            {
                                if (!sw)
                                    continue;
                                auto &fp = sw->fetch_policy();
                                if (fp.block_ordinal == request.block_ordinal &&
                                    fp.distribution == request.distribution)
                                    fp.fetch_macro_range_if_needed(request.begin, request.end);
                            }
                            continue;
                        }
                        if (request.kind != core::SamplingKind::Nodes || request.nodes.empty())
                            continue;
                        for (auto &sw : gpu_collision_sweeps)
                        {
                            if (!sw)
                                continue;
                            auto &fp = sw->fetch_policy();
                            std::vector<core::Index> local_nodes;
                            for (const auto &sample : request.nodes)
                            {
                                if (sample.block_ordinal == fp.block_ordinal &&
                                    sample.distribution == fp.distribution)
                                    local_nodes.push_back(sample.node);
                            }
                            if (!local_nodes.empty())
                                fp.fetch_macro_nodes_if_needed(core::span<const core::Index>(
                                    local_nodes.data(), local_nodes.size()));
                        }
                    }
                });

            // The distribution payload is fetched only when an observer declares
            // that it reads it; a snapshot writer is the case that does.
            sim.driver->set_pdf_fetch_callback(
                [gpu_collision_sweeps = ctx.gpu_collision_sweeps]()
                {
                    for (auto &sw : gpu_collision_sweeps)
                        if (sw)
                            sw->fetch_policy().fetch_pdf_if_needed();
                });
        }
#endif // OPENCAL_ENABLE_CUDA
    }

} // namespace opencal
