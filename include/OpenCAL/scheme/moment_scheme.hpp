#pragma once
// ============================================================================
//  moment_scheme.hpp — the Moment representation scheme
// ============================================================================
//
//  One header per representation, mirroring pdf_scheme.hpp:
//
//    MomentScheme — assembly-level IStepScheme: the logical stage
//                   order a Driver executes.
//    HOMEEngine   — the engine the stages lower to: one or more
//                   halo-padded MomentBlocks advanced over (rho, u, Pi).
//
//  A driver only ever sees MomentScheme through IStepScheme; the
//  moment engine is an implementation detail of the moment stages.

#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/interfaces/ISweepHost.hpp>
#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/backend/moment_gpu.hpp>
#include <OpenCAL/boundaries/moment/boundaries.hpp>
#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/boundaries/moment/cut_link_wall.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/force_accumulator.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/pipeline/moment_block.hpp>
#include <OpenCAL/pipeline/performance_timer.hpp>
#include <OpenCAL/representation/moment/state.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

namespace opencal::scheme {

    /// Communication strategy for a decomposed moment grid.
    ///
    /// 设备后端参与 halo 交换的入口。交换策略只持有拓扑与传输层，设备状态
    /// 归各块自己的设备引擎；策略把每个发送/接收列表交给这里，由具体后端
    /// 在设备层完成打包、解包与缓存刷新，避免宿主层在两次同步之间被当成
    /// 权威数据读出旧一步的值。
    class IMomentDeviceHalo
    {
    public:
        virtual ~IMomentDeviceHalo() = default;

        /// 把本地块 `block_index` 的 `count` 个节点按 halo 载荷布局打包进
        /// 宿主缓冲 `buffer`（长度 count * payload_size）。
        virtual void pack_block_halo(int block_index,
                                     const core::Index *nodes,
                                     core::Index count,
                                     core::real_t *buffer) = 0;

        /// 把宿主缓冲 `buffer` 写进本地块 `block_index` 的 `count` 个 ghost
        /// 节点，并刷新它们的项缓存。
        virtual void unpack_block_halo(int block_index,
                                       const core::Index *nodes,
                                       core::Index count,
                                       const core::real_t *buffer) = 0;
    };

    /// The exchange runs between stage I (which caches the post-collision Pi)
    /// and stage II (which gathers from neighbours).  A serial run has no
    /// strategy and skips both hooks.
    template <typename Lattice, class MacroT, class PiT, class SgsModel>
    class IMomentHalo
    {
    public:
        using block_t = opencal::pipeline::MomentBlock<Lattice, MacroT, PiT, SgsModel>;

        virtual ~IMomentHalo() = default;

        /// `device` 非空时所有打包/解包都经它路由到设备状态；为空时按宿主
        /// 层交换。
        virtual void exchange(std::vector<std::unique_ptr<block_t>> &blocks,
                              IMomentDeviceHalo *device = nullptr) = 0;

        virtual void reduce_force(
            domain::ForceAccumulator<Lattice::D> &force) = 0;
    };

    template <typename Lattice = core::lattice::D2Q9,
              class MacroT = core::real_t, class PiT = core::real_t,
              class SgsModel = opencal::dynamics::relaxation::NoSgs>
    class HOMEEngine : public IMomentDeviceHalo
    {
    public:
        static constexpr int dim = Lattice::D;

        using kernel_t = opencal::dynamics::relaxation::MomentRelaxationKernel<Lattice, MacroT, PiT, SgsModel>;
        using grid_t = typename kernel_t::Grid;
        using storage_t = opencal::representation::moment::MomentStorage<dim, MacroT, PiT>;
        using view_t = opencal::representation::moment::MomentView<dim, MacroT, PiT>;
        using boundary_t = boundaries::moment::IMomentBoundary<dim, MacroT, PiT>;
        using context_t = boundaries::moment::BoundaryContext<dim, MacroT, PiT>;
        using registry_t = boundaries::moment::BoundaryRegistry<dim, MacroT, PiT>;
        using accumulator_t = domain::ForceAccumulator<dim>;
        using block_t = opencal::pipeline::MomentBlock<Lattice, MacroT, PiT, SgsModel>;
        using halo_t = IMomentHalo<Lattice, MacroT, PiT, SgsModel>;

        // ── construction ────────────────────────────────────────────────────

        /// Serial / single-block construction (zero halo).
        HOMEEngine(grid_t grid, core::span<const std::uint8_t> solid,
                         core::span<const core::SurfaceData> links,
                         core::real_t omega,
                         domain::ForceReference<dim> reference = {},
                         SgsModel sgs = {},
                         BackendKind backend =
                             BackendKind::CpuSerial)
            : HOMEEngine(
                  grid, solid, links,
                  std::make_shared<storage_t>(grid.num_nodes()), omega,
                  reference, sgs, backend) {}

        /// Same, with storage supplied by a state factory.  The block then
        /// advances the shared buffers instead of allocating its own state,
        /// which is what lets a model's declaration own the storage.
        HOMEEngine(grid_t grid, core::span<const std::uint8_t> solid,
                         core::span<const core::SurfaceData> links,
                         std::shared_ptr<storage_t> storage,
                         core::real_t omega,
                         domain::ForceReference<dim> reference = {},
                         SgsModel sgs = {},
                         BackendKind backend =
                             BackendKind::CpuSerial)
            : grid_spec_(spec_from_grid(grid)), backend_(backend), omega_(omega),
              force_(reference)
        {
            std::vector<std::uint8_t> solid_copy(solid.begin(), solid.end());
            std::vector<core::SurfaceData> link_copy(links.begin(), links.end());
            domain::BlockDomain domain(0, grid.nx, grid.ny, grid.nz,
                                       /*halo=*/0, 0, 0);
            blocks_.push_back(std::make_unique<block_t>(
                std::move(domain), grid, std::move(solid_copy),
                std::move(link_copy), std::move(storage), omega, sgs));
            force_.resize_zones(blocks_.front()->wall_force.num_zones());
            init_gpu_block_slots();
        }

        /// Decomposed construction: the caller supplies halo-padded blocks and
        /// the communication strategy (nullptr for pure local blocks).
        HOMEEngine(GridSpec grid_spec,
                         std::vector<std::unique_ptr<block_t>> blocks,
                         std::unique_ptr<halo_t> halo,
                         core::real_t omega,
                         domain::ForceReference<dim> reference = {},
                         BackendKind backend =
                             BackendKind::CpuSerial)
            : grid_spec_(grid_spec), blocks_(std::move(blocks)),
              halo_(std::move(halo)), backend_(backend), omega_(omega),
              force_(reference)
        {
            if (blocks_.empty())
                throw std::invalid_argument(
                    "HOMEEngine: a decomposition needs at least one block");
            std::size_t zones = 0;
            for (const auto &block : blocks_)
                zones = std::max(zones, block->wall_force.num_zones());
            force_.resize_zones(zones);
            init_gpu_block_slots();
        }

        // The kernel keeps spans into each block's vectors; copying or moving a
        // simulation would leave those spans pointing at the wrong object.
        HOMEEngine(const HOMEEngine &) = delete;
        HOMEEngine &operator=(const HOMEEngine &) = delete;
        HOMEEngine(HOMEEngine &&) = delete;
        HOMEEngine &operator=(HOMEEngine &&) = delete;

        // ── configuration ───────────────────────────────────────────────────

        // Boundary construction and registration live on MomentScheme: the
        // sweeps and the scheme must share one boundary instance per patch.

        // ── stage operations ────────────────────────────────────────────────

        /// Clears per-step force accumulators. Must precede any stage that adds
        /// wall contributions.
        void begin_step()
        {
            reset_force();
        }

        /// First fused full-grid pass: the node-local collision/emit step.
        /// The logical Reconstruct + Collide stages are folded here so the CPU
        /// backend touches the grid once.  Pre-stream boundaries are sweeps run
        /// by the scheme before this pass.
        void collide_emit_pass()
        {
            if (uses_gpu())
            {
                // 本步将改写设备层，之前按 (step, parity) 缓存的同步结果失效。
                host_sync_valid_ = false;
                // 宿主持有最新状态（初始化、复位外力）时先上传一次，之后
                // 当前层一直留在设备上，热循环里没有逐步的 H2D。
                if (gpu_host_dirty_)
                {
                    for (auto &gb : gpu_blocks_)
                        gb->engine->upload_current();
                    gpu_host_dirty_ = false;
                }
                for (auto &gb : gpu_blocks_)
                    gb->engine->collide();
                return;
            }
            for (auto &block : blocks_)
            {
                auto cur = block->current_view();
                block->kernel->stage_i_collide(cur, backend_);
            }
        }

        /// Second fused full-grid pass: gather from fluid neighbours and apply
        /// the sparse cut-link wall correction.  Logical Stream is folded here;
        /// post-stream boundaries are sweeps run by the scheme afterwards.
        void stream_commit_pass()
        {
            if (uses_gpu())
            {
                host_sync_valid_ = false;
                // 每个块有自己的移动壁速度与补丁表；两者都可能晚于
                // enable_gpu 注册，所以每步同步一次，内容不变时引擎不会重传。
                for (std::size_t local_block_index = 0; local_block_index < gpu_blocks_.size();
                     ++local_block_index)
                {
                    auto &gb = *gpu_blocks_[local_block_index];
                    const auto &block = *blocks_[local_block_index];
                    gpu_zone_velocity_.assign(
                        block.zone_wall_velocity.size(),
                        std::array<core::real_t, 3>{core::real_t(0),
                                                    core::real_t(0),
                                                    core::real_t(0)});
                    for (std::size_t z = 0; z < gpu_zone_velocity_.size(); ++z)
                    {
                        for (int d = 0; d < dim; ++d)
                            gpu_zone_velocity_[z][static_cast<std::size_t>(d)] =
                                block.zone_wall_velocity[z]
                                    [static_cast<std::size_t>(d)];
                    }
                    gb.engine->set_zone_wall_velocity(gpu_zone_velocity_);

                    if (gpu_patches_dirty_[local_block_index])
                    {
                        gb.engine->set_patches(gpu_patches_[local_block_index]);
                        gpu_patches_dirty_[local_block_index] = false;
                    }

                    // 两段之外，gather 末尾还会跑 cut-link 壁面内核；
                    // download_next 只取发散标志与壁面力，发散时才整体回写
                    // 下一层。
                    gb.engine->gather();
                    gb.engine->download_next();
                }
                return;
            }
            for (auto &block : blocks_)
            {
                auto cur = block->current_view();
                auto nxt = block->next_view();
                block->kernel->stage_ii_gather(cur, nxt, block->update_nodes,
                                               backend_);

                boundaries::moment::apply_cut_link_wall(
                    *block->kernel, cur, nxt, block->links, block->solid,
                    block->zone_wall_velocity, block->wall_force);
            }
        }

        /// Reduces wall-force contributions into the accumulator.  Runs after
        /// the post-stream boundary stage, the last producer of wall data.
        void commit_force()
        {
            collect_force();
        }

        /// Exchanges post-collision moments; a serial run has no strategy.
        void exchange_stage()
        {
            if (halo_)
                halo_->exchange(blocks_, uses_gpu() ? this : nullptr);
        }

        /// Publishes the produced layer and advances the step counter.  This is
        /// the moment commit point: nothing reads the state before the scheme
        /// commits it.
        void swap_stage()
        {
            for (auto &block : blocks_)
                block->storage->swap();
            if (uses_gpu())
            {
                for (auto &gb : gpu_blocks_)
                    gb->engine->swap();
                host_sync_valid_ = false;
            }
            ++step_;
        }

        // ── access ──────────────────────────────────────────────────────────

        std::uint64_t step_index() const { return step_; }

        /// Overwrite the published counter when a snapshot supplies it.
        void set_step(std::uint64_t step)
        {
            step_ = step;
            host_sync_valid_ = false;
        }

        /// Align every local block and the device mirror to the layer index a
        /// restored snapshot was saved on.  The device engine keeps its own
        /// copy of the index; leaving it at the initial layer would make the
        /// first collide read the other layer and overwrite restored data.
        void set_current_parity(int parity)
        {
            for (auto &block : blocks_)
                block->storage->set_current_index(parity);
            if (uses_gpu())
            {
                for (auto &gb : gpu_blocks_)
                    gb->engine->set_parity(parity);
                host_sync_valid_ = false;
            }
        }

        /// The host layers were rewritten, so a device backend must re-upload.
        void mark_host_dirty()
        {
            if (uses_gpu())
            {
                gpu_host_dirty_ = true;
                host_sync_valid_ = false;
            }
        }

        /// 本 rank 全部本地块共同指向的当前层号；块之间层号不一致说明装配或
        /// 恢复把不同轮的层拼在了一起，直接拒绝，避免按层号读取时混用两套状态。
        int current_parity() const
        {
            if (blocks_.empty())
                throw std::logic_error(
                    "HOMEEngine: no local block to report a current layer");
            const int parity = blocks_.front()->storage->current_index();
            for (std::size_t b = 1; b < blocks_.size(); ++b)
            {
                if (blocks_[b]->storage->current_index() != parity)
                    throw std::logic_error(
                        "HOMEEngine: local blocks disagree on the current layer");
            }
            return parity;
        }

        core::real_t omega() const { return omega_; }

        /// Runtime switch of the node-local execution policy.  The time loop,
        /// the MPI strategy and the kernel never name a concrete policy.
        void set_backend(BackendKind kind) { backend_ = kind; }
        BackendKind backend() const { return backend_; }

        /// Uniform body force forwarded to every block kernel.
        void set_body_force(const std::array<core::real_t, dim> &force)
        {
            body_force_ = force;
            for (auto &block : blocks_)
                block->kernel->set_body_force(force);
            if (uses_gpu())
            {
                // 外力按值传给每次 launch，不需要重新上传网格。
                std::array<core::real_t, 3> f3{};
                for (int d = 0; d < dim; ++d)
                    f3[static_cast<std::size_t>(d)] = force[d];
                for (auto &gb : gpu_blocks_)
                    gb->engine->set_body_force(f3);
            }
        }
        const std::array<core::real_t, dim> &body_force() const
        {
            return body_force_;
        }

        const grid_t &grid() const { return blocks_.front()->grid; }
        const GridSpec &grid_spec() const { return grid_spec_; }

        const std::vector<std::uint8_t> &solid_mask() const
        {
            return blocks_.front()->solid;
        }
        const std::vector<core::SurfaceData> &cut_links() const
        {
            return blocks_.front()->links;
        }

        // ── device backend ──────────────────────────────────────────────────
        //
        // 每个本地块挂一个设备引擎：同 rank 的块共用一张卡，块间独立流与
        // 独立缓冲。设备后端替换两个融合段内部（gather 末尾再跟 cut-link
        // 壁面内核和非周期面补丁），schedule、boundary 阶段和观测链不变。
        // 不支持的碰撞规则在这里一次拒绝，避免内核里出现半支持的路径。

        /// Attach one device engine per local block.  Returns false and fills
        /// `error` when the geometry or the physics is outside the device
        /// subset, when local blocks on this rank have different dimensions,
        /// or when the build has no CUDA backend.
        bool enable_gpu(std::string &error)
        {
            static_assert(std::is_same_v<MacroT, core::real_t> &&
                              std::is_same_v<PiT, core::real_t>,
                          "the device moment kernel stores compute precision; "
                          "decode quantized storage first");

            error.clear();
            if (uses_gpu())
            {
                error = "the device moment engine is already attached";
                return false;
            }
            if (blocks_.empty())
            {
                error = "the device moment engine needs at least one local block";
                return false;
            }

            // 同 rank 的块必须同尺寸：设备层的节点映射按块自己的局部网格
            // 解码，而多块共用同一套按 rank 常量的偏移表做批量校验与拷贝，
            // 尺寸不一致时偏移无法统一，直接在挂载期拒绝。
            if (blocks_.size() > 1)
            {
                const auto &base = blocks_.front()->block_domain;
                for (std::size_t local_block_index = 1; local_block_index < blocks_.size();
                     ++local_block_index)
                {
                    const auto &block_domain = blocks_[local_block_index]->block_domain;
                    if (block_domain.nx() != base.nx() || block_domain.ny() != base.ny() ||
                        block_domain.nz() != base.nz())
                    {
                        error = "the device moment backend requires every block "
                                "on a rank to have the same local dimensions; "
                                "block " +
                                std::to_string(block_domain.block_id()) + " is " +
                                std::to_string(block_domain.nx()) + "x" +
                                std::to_string(block_domain.ny()) + "x" +
                                std::to_string(block_domain.nz()) + " while block " +
                                std::to_string(base.block_id()) + " is " +
                                std::to_string(base.nx()) + "x" + std::to_string(base.ny()) + "x" +
                                std::to_string(base.nz());
                        return false;
                    }
                }
            }

            std::vector<std::unique_ptr<GpuBlockState>> built;
            built.reserve(blocks_.size());
            for (std::size_t local_block_index = 0; local_block_index < blocks_.size();
                 ++local_block_index)
            {
                auto &block = *blocks_[local_block_index];
                // 松弛规则：设备内核只实现 BGK 与 CentralMoment；Cumulant
                // 需要完整的矩变换链，在这里明确拒绝。
                const std::string collision_name =
                    block.kernel->collision_name();
                backend::MomentGpuCollision kind;
                if (collision_name == "BGK")
                    kind = backend::MomentGpuCollision::Bgk;
                else if (collision_name == "CentralMoment")
                    kind = backend::MomentGpuCollision::CentralMoment;
                else
                {
                    error = "block " + std::to_string(block.block_domain.block_id()) +
                            ": the device moment kernel does not implement the '" + collision_name +
                            "' collision yet; use BGK or CentralMoment";
                    return false;
                }

                auto &storage = *block.storage;
                if (storage.current().macro.padded_nodes() !=
                        storage.current().pi.padded_nodes() ||
                    storage.current().macro.num_nodes() !=
                        storage.current().pi.num_nodes())
                {
                    error = "block " + std::to_string(block.block_domain.block_id()) +
                            ": the moment layers have inconsistent strides; "
                            "the device copy needs one stride for every "
                            "component";
                    return false;
                }

                // 亚格子模型与常数从块内核取出，保证设备与宿主使用同一份
                // 类型和同一个系数，而不是在挂载处重新解释配置项。
                backend::MomentGpuSgs gpu_sgs = backend::MomentGpuSgs::None;
                switch (block.kernel->sgs_variant())
                {
                case SgsVariant::None:
                    gpu_sgs = backend::MomentGpuSgs::None;
                    break;
                case SgsVariant::Smagorinsky:
                    gpu_sgs = backend::MomentGpuSgs::Smagorinsky;
                    break;
                case SgsVariant::Wale:
                    gpu_sgs = backend::MomentGpuSgs::Wale;
                    break;
                default:
                    error = "block " + std::to_string(block.block_domain.block_id()) +
                            ": the device moment kernel does not support the "
                            "configured SGS model";
                    return false;
                }

                backend::MomentGpuConfig config;
                config.transform = block.grid.transform;
                if (config.transform.nx <= 0 && config.transform.ny <= 0 &&
                    config.transform.nz <= 0)
                {
                    config.transform.nx = block.grid.nx;
                    config.transform.ny = block.grid.ny;
                    config.transform.nz = block.grid.nz;
                    config.transform.periodic_mask = static_cast<std::uint8_t>(
                        (block.grid.periodic[0] ? 1u : 0u) | (block.grid.periodic[1] ? 2u : 0u) |
                        (block.grid.periodic[2] ? 4u : 0u));
                }
                config.dimension = dim;
                config.q = Lattice::Q;
                config.n_macro = storage_t::layout::n_macro;
                config.n_pi = storage_t::layout::n_pi;
                config.num_nodes = storage.num_nodes();
                config.stride = storage.current().macro.padded_nodes();
                config.reconstruction_order =
                    block.kernel->reconstruction_order();
                config.collision = kind;
                config.sgs = gpu_sgs;
                config.omega = omega_;
                if (gpu_sgs == backend::MomentGpuSgs::Smagorinsky)
                    config.smagorinsky_cs = block.kernel->sgs_coefficient();
                else if (gpu_sgs == backend::MomentGpuSgs::Wale)
                    config.wale_cw = block.kernel->sgs_coefficient();
                for (int d = 0; d < dim; ++d)
                    config.body_force[static_cast<std::size_t>(d)] =
                        body_force_[static_cast<std::size_t>(d)];
                config.halo_payload = 1 + dim + storage_t::layout::n_pi + 1;

                // 几何：固体位图、归属掩码与 cut link 表由引擎建时整块拷到
                // 设备。壁面力的归约结果每步写回这里，再摊进 block 的累加器。
                config.solid =
                    block.solid.empty() ? nullptr : block.solid.data();
                const auto &owned = block.kernel->owned_mask();
                config.owned = owned.empty() ? nullptr : owned.data();
                config.links =
                    block.links.empty() ? nullptr : block.links.data();
                config.num_links = block.links.size();

                auto gb = std::make_unique<GpuBlockState>();
                gb->force_zones =
                    static_cast<int>(block.wall_force.num_zones());
                gb->force_records.assign(
                    static_cast<std::size_t>(1 + gb->force_zones) *
                        boundaries::moment::WallForceSink<dim>::record_size(),
                    core::real_t(0));
                config.wall_force = gb->force_records.data();
                config.force_zones = gb->force_zones;

                backend::MomentGpuHostLayers layers;
                for (int layer = 0; layer < 2; ++layer)
                {
                    layers.macro[layer] = storage.state(layer).macro.data();
                    layers.pi[layer] = storage.state(layer).pi.data();
                }

                gb->engine =
                    backend::make_moment_gpu_engine(config, layers, error);
                if (!gb->engine)
                    return false;
                // 设备引擎默认停在 0 层；挂载时宿主可能已在另一层，层号
                // 不对齐会让首次上传与碰撞读写错层并覆盖恢复出的权威状态。
                gb->engine->set_parity(storage.current_index());
                built.push_back(std::move(gb));
            }

            gpu_blocks_ = std::move(built);
            backend_ = BackendKind::Cuda;
            gpu_host_dirty_ = true; // 宿主状态此刻是权威
            host_sync_valid_ = false;
            return true;
        }

        bool uses_gpu() const { return !gpu_blocks_.empty(); }

        bool gpu_diverged() const
        {
            for (const auto &gb : gpu_blocks_)
                if (gb->engine->diverged())
                    return true;
            return false;
        }

        const char *gpu_name() const
        {
            return gpu_blocks_.empty() ? "" : gpu_blocks_.front()->engine->name();
        }

        /// 设备侧 halo 交换入口：把块 `block_index` 的节点列表转给该块的
        /// 设备引擎，所有打包与解包都发生在权威设备层上。
        void pack_block_halo(int block_index, const core::Index *nodes,
                             core::Index count, core::real_t *buffer) override
        {
            gpu_engine_at(block_index).pack_halo(nodes, count, buffer);
        }

        void unpack_block_halo(int block_index, const core::Index *nodes,
                               core::Index count,
                               const core::real_t *buffer) override
        {
            gpu_engine_at(block_index).unpack_halo(nodes, count, buffer);
        }

        /// 追加一批非周期面补丁（MomentScheme::add_boundary 逐 zone 调用）。
        /// 补丁只是节点列表，注册完之后不再变化；置脏标记让下一段 stream
        /// 下发一次。CPU 路径上这些条目没有任何作用。
        void add_gpu_patches(int block_index,
                             const std::vector<backend::MomentGpuPatch> &patches)
        {
            if (patches.empty())
                return;
            if (block_index < 0 ||
                static_cast<std::size_t>(block_index) >= gpu_patches_.size())
                throw std::out_of_range("HOMEEngine: gpu patch block index");
            const std::size_t local_block_index = static_cast<std::size_t>(block_index);
            gpu_patches_[local_block_index].insert(gpu_patches_[local_block_index].end(),
                                                   patches.begin(), patches.end());
            gpu_patches_dirty_[local_block_index] = true;
        }

        /// Device-to-host hook.  IO readers operate on host memory, so a GPU
        /// backend installs a copy here and calls sync_to_host() before a
        /// writer touches the state.  Empty means the state is already host
        /// resident.
        using host_sync_fn = std::function<void()>;
        void set_host_sync(host_sync_fn fn) { host_sync_ = std::move(fn); }
        bool has_host_sync() const
        {
            return static_cast<bool>(host_sync_) || uses_gpu();
        }
        /// Pull the authoritative layer to the host.  A device run only copies
        /// when the device actually owns the state; between initialization and
        /// the first collide the host is still the source.  Repeated requests
        /// within the same (step, parity) reuse the copy already taken; every
        /// device write or clock change invalidates that record.
        void sync_to_host()
        {
            if (uses_gpu())
            {
                if (!gpu_host_dirty_)
                {
                    const int parity = current_parity();
                    if (host_sync_valid_ && host_sync_step_ == step_ &&
                        host_sync_parity_ == parity)
                        return;
                    for (auto &gb : gpu_blocks_)
                        gb->engine->download_current();
                    host_sync_valid_ = true;
                    host_sync_step_ = step_;
                    host_sync_parity_ = parity;
                }
                return;
            }
            if (host_sync_)
                host_sync_();
        }

        storage_t &storage() { return *blocks_.front()->storage; }
        const storage_t &storage() const { return *blocks_.front()->storage; }

        kernel_t &kernel() { return *blocks_.front()->kernel; }
        const kernel_t &kernel() const { return *blocks_.front()->kernel; }

        accumulator_t &force() { return force_; }
        const accumulator_t &force() const { return force_; }

        const std::vector<core::Index> &interior_nodes() const
        {
            return blocks_.front()->update_nodes;
        }

        std::size_t num_local_blocks() const { return blocks_.size(); }

        block_t &block(int index) { return block_at(index); }
        const block_t &block(int index) const { return block_at(index); }

        /// Views of the two layers of the first block as they stand now.
        view_t current_view()
        {
            return blocks_.front()->current_view();
        }
        view_t next_view()
        {
            return blocks_.front()->next_view();
        }

        /// Cold-path, representation-typed view of the first block's current
        /// layer.  This is what lets the rest of the system treat a moment
        /// simulation as an IStateStorage source, the same way a PDF
        /// distribution exposes pdf_state().
        opencal::representation::moment::MomentStateView<dim, MacroT, PiT> moment_state()
        {
            // A device run keeps its authoritative layer on the GPU; export
            // paths read host memory.
            if (uses_gpu())
                sync_to_host();
            return blocks_.front()->state_view();
        }

        /// Overwrite both layers of every block.  `init` receives the global
        /// coordinate; padded ghost nodes outside a periodic wrap are filled
        /// with `ghost_rho`, zero velocity and zero Pi.
        template <class Init>
        void initialize(Init init, core::real_t ghost_rho = core::real_t(1))
        {
            const domain::GridGeometry global_grid(grid_spec_);
            for (auto &block : blocks_)
            {
                const domain::BlockGeometry geometry(block->block_domain, global_grid);
                auto apply = [&](view_t view)
                {
                    geometry.for_each_memory_cell(
                        [&](const core::LatticeIndex &, const core::LatticeIndex &global_cell,
                            core::Index n)
                        {
                            if (!global_grid.box().contains(global_cell))
                            {
                                view.set_rho(n, ghost_rho);
                                for (int d = 0; d < dim; ++d)
                                    view.set_u(n, d, core::real_t(0));
                                for (int c = 0;
                                     c < opencal::representation::moment::MomentLayout<dim>::n_pi;
                                     ++c)
                                    view.set_pi(n, c, core::real_t(0));
                                return;
                            }
                            init(global_cell.x, global_cell.y, global_cell.z, view, n);
                        });
                };
                apply(block->current_view());
                apply(block->next_view());
            }
            // 宿主刚被整体重写，下一次 collide 之前必须重新上传。
            if (uses_gpu())
            {
                gpu_host_dirty_ = true;
                host_sync_valid_ = false;
            }
        }

        /// Visit every inner (non-halo) node with its global coordinate and
        /// local memory index.  Solid nodes are included; a caller can skip
        /// them by consulting its own mask.
        template <class Fn>
        void for_each_inner(Fn fn)
        {
            const domain::GridGeometry global_grid(grid_spec_);
            for (auto &block : blocks_)
            {
                auto view = block->current_view();
                const domain::BlockGeometry geometry(block->block_domain, global_grid);
                geometry.for_each_inner_cell(
                    [&](const core::LatticeIndex &, const core::LatticeIndex &global_cell,
                        core::Index n)
                    { fn(global_cell.x, global_cell.y, global_cell.z, view, n); });
            }
        }

    private:
        void init_gpu_block_slots()
        {
            gpu_patches_.resize(blocks_.size());
            gpu_patches_dirty_.assign(blocks_.size(), false);
        }

        backend::MomentGpuEngine &gpu_engine_at(int block_index)
        {
            if (uses_gpu() == false)
                throw std::logic_error("HOMEEngine: device backend is not attached");
            if (block_index < 0 ||
                static_cast<std::size_t>(block_index) >= gpu_blocks_.size())
                throw std::out_of_range("HOMEEngine: device block index");
            return *gpu_blocks_[static_cast<std::size_t>(block_index)]->engine;
        }

        block_t &block_at(int index)
        {
            if (index < 0 || static_cast<std::size_t>(index) >= blocks_.size())
                throw std::out_of_range("HOMEEngine: block index");
            return *blocks_[static_cast<std::size_t>(index)];
        }
        const block_t &block_at(int index) const
        {
            if (index < 0 || static_cast<std::size_t>(index) >= blocks_.size())
                throw std::out_of_range("HOMEEngine: block index");
            return *blocks_[static_cast<std::size_t>(index)];
        }

        static GridSpec spec_from_grid(const grid_t &grid)
        {
            GridSpec spec;
            spec.Nx = static_cast<core::Index>(grid.nx);
            spec.Ny = static_cast<core::Index>(grid.ny);
            spec.Nz = static_cast<core::Index>(grid.nz);
            spec.per_x = grid.periodic[0];
            spec.per_y = grid.periodic[1];
            spec.per_z = grid.periodic[2];
            return spec;
        }

        void reset_force()
        {
            for (auto &block : blocks_)
                block->wall_force.reset();
            force_.reset();
        }

        void collect_force()
        {
            // 设备路径：各块归约结果已经在 download_next() 里取回，这里把每
            // 块的记录摊回它自己的累加器，再做跨块相加与原点平移。
            if (uses_gpu())
            {
                for (std::size_t local_block_index = 0; local_block_index < gpu_blocks_.size();
                     ++local_block_index)
                {
                    const auto &gb = *gpu_blocks_[local_block_index];
                    if (!gb.force_records.empty())
                        blocks_[local_block_index]->wall_force.assign_flat(
                            gb.force_records.data(), static_cast<std::size_t>(1 + gb.force_zones));
                }
            }

            for (auto &block : blocks_)
            {
                const std::size_t zones = block->wall_force.num_zones();
                if (force_.num_zones() < zones)
                    force_.resize_zones(zones);

                // The kernel accumulates about the block origin; shift to the
                // global origin with r x F.
                const int rx =
                    static_cast<int>(block->block_domain.off_x()) - block->block_domain.halo_x();
                const int ry =
                    static_cast<int>(block->block_domain.off_y()) - block->block_domain.halo_y();
                const int rz =
                    static_cast<int>(block->block_domain.off_z()) - block->block_domain.halo_z();

                for (std::size_t z = 0; z < zones; ++z)
                {
                    const int zone = static_cast<int>(z);
                    const auto force_v = block->wall_force.zone_force(zone);
                    const auto pressure_v =
                        block->wall_force.zone_pressure_force(zone);
                    const auto viscous_v =
                        block->wall_force.zone_viscous_force(zone);
                    auto moment = block->wall_force.zone_moment(zone);

                    std::array<core::real_t, 3> f3{
                        core::real_t(0), core::real_t(0), core::real_t(0)};
                    for (int d = 0; d < dim; ++d)
                        f3[static_cast<std::size_t>(d)] = force_v[d];

                    const core::real_t mx = moment[0] +
                                            core::real_t(ry) * f3[2] -
                                            core::real_t(rz) * f3[1];
                    const core::real_t my = moment[1] +
                                            core::real_t(rz) * f3[0] -
                                            core::real_t(rx) * f3[2];
                    const core::real_t mz = moment[2] +
                                            core::real_t(rx) * f3[1] -
                                            core::real_t(ry) * f3[0];

                    force_.add_zone(zone, force_v, pressure_v, viscous_v,
                                    {mx, my, mz});
                }
            }

            if (halo_)
                halo_->reduce_force(force_);
            else
                force_.reduce();
        }

        /// 每个本地块的设备状态：独立引擎与壁面力落点。记录 0 是总计，
        /// 记录 1 + z 是 zone z。
        struct GpuBlockState
        {
            std::unique_ptr<backend::MomentGpuEngine> engine;
            std::vector<core::real_t> force_records;
            int force_zones = 0;
        };

        GridSpec grid_spec_;
        std::array<core::real_t, dim> body_force_{};
        std::vector<std::unique_ptr<block_t>> blocks_;
        std::unique_ptr<halo_t> halo_;
        /// 每个本地块一个设备引擎；为空表示纯 CPU。
        std::vector<std::unique_ptr<GpuBlockState>> gpu_blocks_;
        /// 宿主层比设备层新（初始化、复位外力），下一次 collide 前要上传。
        bool gpu_host_dirty_ = false;
        /// 上一次整层 D2H 已取回的 (step, parity)；同步请求与设备写入都会
        /// 撤销它，同一状态重复同步时不再传输。
        bool host_sync_valid_ = false;
        std::uint64_t host_sync_step_ = 0;
        int host_sync_parity_ = 0;
        /// 每步传给设备引擎的移动壁速度镜像（zone 顺序、3 分量定长）。
        std::vector<std::array<core::real_t, 3>> gpu_zone_velocity_;
        /// 每块的非周期面补丁设备镜像；注册边界时累加，置脏后由下一段
        /// stream 下发。
        std::vector<std::vector<backend::MomentGpuPatch>> gpu_patches_;
        std::vector<bool> gpu_patches_dirty_;
        BackendKind backend_ = BackendKind::CpuSerial;
        host_sync_fn host_sync_;
        core::real_t omega_;
        accumulator_t force_;
        std::uint64_t step_ = 0;
    };

namespace detail {

/// Rebuild the per-step boundary context from the block's current layers.
/// Views are layer-bound, so the context never outlives one execute() call.
template <typename Block>
typename Block::boundary_context_t make_moment_boundary_context(
    Block &block, core::Index step)
{
    return typename Block::boundary_context_t{
        block.current_view(), block.next_view(), core::real_t(1), block.omega,
        static_cast<std::uint64_t>(step)};
}

} // namespace detail

/**
 * @brief Moment boundary contribution at the pre-stream stage.
 *
 * Holds the block plus the shared condition instance the scheme registered for
 * both stages, so a stateful boundary sees the same object before collision
 * and after gather.
 */
template <typename Lattice, class MacroT, class PiT, class SgsModel>
class MomentPreStreamBoundarySweep final : public core::ISweep {
public:
    using block_t = pipeline::MomentBlock<Lattice, MacroT, PiT, SgsModel>;
    using condition_t = typename block_t::boundary_condition_t;

    MomentPreStreamBoundarySweep(block_t &block,
                                 std::shared_ptr<condition_t> boundary)
        : block_(block), boundary_(std::move(boundary))
    {
        if (!boundary_)
            throw std::invalid_argument(
                "MomentPreStreamBoundarySweep: boundary must not be null");
    }

    void execute(int /*parity*/, core::Index step) override
    {
        auto context = detail::make_moment_boundary_context(block_, step);
        boundary_->apply(StepStage::Reconstruct,
                         core::span<const core::Index>{}, context);
    }

private:
    block_t &block_;
    std::shared_ptr<condition_t> boundary_;
};

/**
 * @brief Moment boundary contribution at the post-stream stage.
 *
 * Runs after gather and the sparse cut-link wall correction, before the wall
 * force is reduced.
 */
template <typename Lattice, class MacroT, class PiT, class SgsModel>
class MomentPostStreamBoundarySweep final : public core::ISweep {
public:
    using block_t = pipeline::MomentBlock<Lattice, MacroT, PiT, SgsModel>;
    using condition_t = typename block_t::boundary_condition_t;

    MomentPostStreamBoundarySweep(block_t &block,
                                  std::shared_ptr<condition_t> boundary)
        : block_(block), boundary_(std::move(boundary))
    {
        if (!boundary_)
            throw std::invalid_argument(
                "MomentPostStreamBoundarySweep: boundary must not be null");
    }

    void execute(int /*parity*/, core::Index step) override
    {
        auto context = detail::make_moment_boundary_context(block_, step);
        boundary_->apply(StepStage::ApplyBoundary,
                         core::span<const core::Index>{}, context);
    }

private:
    block_t &block_;
    std::shared_ptr<condition_t> boundary_;
};

/**
 * @brief Moment update expressed as the logical stage schedule.
 *
 * Owns the HOME stage order and maps each StepStage to the
 * engine's stage operations so pipeline types stay free of StepSchedule
 * orchestration.
 */
template <typename Lattice = core::lattice::D2Q9,
          class MacroT = core::real_t, class PiT = core::real_t,
          class SgsModel = opencal::dynamics::relaxation::NoSgs>
class MomentScheme final : public core::IStepScheme, public ISweepHost {
public:
    using engine_t = HOMEEngine<Lattice, MacroT, PiT, SgsModel>;

    MomentScheme(std::unique_ptr<engine_t> engine,
                 pipeline::PerformanceRegistry &perf)
        : engine_(std::move(engine)),
          perf_registry_(perf),
          schedule_(default_schedule())
    {
        if (!engine_) {
            throw std::invalid_argument(
                "MomentScheme: engine must not be null");
        }
    }

    // ── sweep assembly ──────────────────────────────────────────────────

    /// A sweep plus a label and its pre-resolved timing index.
    struct NamedSweep {
        std::shared_ptr<core::ISweep> sweep;
        std::string label;
        std::size_t perf_id = pipeline::PerformanceRegistry::kNoSweep;
        /// 该 sweep 的语义已经在设备内核里实现（入口与出口面条件）。
        /// 挂上设备后宿主 sweep 不再运行：宿主层此时不是权威，跑了只会写过期
        /// 缓冲。CPU 路径上这个标记没有作用。
        bool device_handled = false;
    };

    /// Moment supports the three wrapper phases.  Core collision and streaming
    /// stay fused, so InnerCollision/OuterCollision are refused for
    /// registration; their buckets only carry the fused passes' timing.
    bool add_sweep(SweepPhase phase,
                   std::shared_ptr<core::ISweep> sweep,
                   std::string label = {}) override
    {
        if (!sweep)
            return false;
        return push_sweep(phase, std::move(sweep), std::move(label),
                          /*device_handled=*/false);
    }

    bool push_sweep(SweepPhase phase,
                    std::shared_ptr<core::ISweep> sweep,
                    std::string label,
                    bool device_handled)
    {
        std::vector<NamedSweep> *bucket = nullptr;
        switch (phase) {
        case SweepPhase::PreCollision:
            bucket = &pre_collision_sweeps_;
            break;
        case SweepPhase::Boundary:
            bucket = &boundary_sweeps_;
            break;
        case SweepPhase::PostCollision:
            bucket = &post_collision_sweeps_;
            break;
        default:
            return false;
        }

        const std::size_t perf_id = perf_registry_.ensure_sweep(label);
        bucket->push_back(
            {std::move(sweep), std::move(label), perf_id, device_handled});
        return true;
    }

    // ── boundary registration ────────────────────────────────────────────

    void add_boundary(BoundaryKind kind,
                      const boundaries::moment::BoundarySpec &spec)
    {
        add_boundary(0, kind, spec);
    }

    /// Build one boundary instance and register the two sweeps that share it:
    /// pre-stream in PreCollision, post-stream in Boundary.
    void add_boundary(int block_index, BoundaryKind kind,
                      const boundaries::moment::BoundarySpec &spec)
    {
        auto &block = engine_->block(block_index);
        auto condition = block.add_boundary(kind, spec);

        // 入口与出口只写下一层的补丁节点，设备内核用同一份 patch 表实现；
        // 对称、周期等条件仍只有宿主 sweep。
        backend::MomentGpuPatch::Kind patch_kind =
            backend::MomentGpuPatch::VelocityInlet;
        const bool device_handled =
            backend::moment_gpu_patch_kind(kind, patch_kind);
        if (device_handled)
            append_gpu_patches(block_index, kind, spec);

        const std::string label = boundaries::boundary_kind_name(kind);
        // PreCollision and Boundary are always supported by this scheme, so a
        // false return would mean the phase table drifted: treat it as an
        // internal error instead of silently dropping a boundary stage.
        const bool pre_ok = push_sweep(
            SweepPhase::PreCollision,
            std::make_shared<MomentPreStreamBoundarySweep<
                Lattice, MacroT, PiT, SgsModel>>(block, condition),
            label, device_handled);
        const bool post_ok = push_sweep(
            SweepPhase::Boundary,
            std::make_shared<MomentPostStreamBoundarySweep<
                Lattice, MacroT, PiT, SgsModel>>(block, condition),
            label + ":post", device_handled);
        if (!pre_ok || !post_ok)
            throw std::logic_error(
                "MomentScheme: boundary sweep phase registration failed");
    }

    /// 把一个面条件摊成设备补丁条目。顺序与注册顺序一致，因此同一节点的多条
    /// 记录（理论上不该出现）在设备上的先后也与 CPU 的 sweep 顺序一致。
    void append_gpu_patches(int block_index, BoundaryKind kind,
                            const boundaries::moment::BoundarySpec &spec)
    {
        backend::MomentGpuPatch base;
        backend::MomentGpuPatch::Kind patch_kind =
            backend::MomentGpuPatch::VelocityInlet;
        if (!backend::moment_gpu_patch_kind(kind, patch_kind))
            throw std::logic_error(
                "MomentScheme: boundary kind has no device patch");
        base.kind = patch_kind;
        base.velocity = spec.velocity;
        base.rho = spec.rho;
        base.coefficient = spec.coefficient;

        std::vector<backend::MomentGpuPatch> entries;
        entries.reserve(spec.patch.size());
        for (const boundaries::PatchNode &p : spec.patch)
        {
            backend::MomentGpuPatch entry = base;
            entry.node = p.node;
            entry.donor = p.donor;
            entry.has_donor = p.has_donor;
            entries.push_back(entry);
        }
        engine_->add_gpu_patches(block_index, entries);
    }

    static const core::StepSchedule &default_schedule() {
        static const core::StepSchedule schedule{
            StepStage::Reconstruct,
            StepStage::Collide,
            StepStage::ExchangeHalo,
            StepStage::Stream,
            StepStage::ApplyBoundary,
            StepStage::EvaluateMoments,
            StepStage::Swap};
        return schedule;
    }

    const core::StepSchedule &schedule() const override { return schedule_; }

    bool step_completed() const override { return last_step_committed_; }

    /// The moment engine owns the counter that its Swap advances.
    core::Index step_index() const override {
        return static_cast<core::Index>(engine_->step_index());
    }

    int current_parity() const override {
        return engine_->current_parity();
    }

    void set_clock(core::Index step, int parity) override {
        engine_->set_step(static_cast<std::uint64_t>(step));
        engine_->set_current_parity(parity);
    }

    void state_restored() override { engine_->mark_host_dirty(); }

    void sync_host_state() override { engine_->sync_to_host(); }

    void execute(StepStage stage,
                 core::span<const core::Index> nodes,
                 int parity) override
    {
        switch (stage) {
        case StepStage::Reconstruct:
            // Reset commit state at step entry; only a finite Swap commits.
            last_step_committed_ = true;
            // Step entry order matches the pre-sweep engine: reset the force
            // accumulators, then run pre-collision sweeps (pre-stream
            // boundaries), then the fused collision pass.
            engine_->begin_step();
            run_sweeps(pre_collision_sweeps_, SweepPhase::PreCollision);
            {
                // The fused collide/emit pass is the update's collision half.
                pipeline::ScopedPhaseTimer timer(perf_registry_,
                                                 SweepPhase::InnerCollision);
                engine_->collide_emit_pass();
            }
            break;
        case StepStage::Collide:
            // Folded into Reconstruct by the CPU backend.
            break;
        case StepStage::ExchangeHalo:
            engine_->exchange_stage();
            break;
        case StepStage::Stream:
            // CPU backend fusion: Stream is the gather + cut-link wall pass.
            {
                // The fused gather/wall pass is the update's streaming half.
                pipeline::ScopedPhaseTimer timer(perf_registry_,
                                                 SweepPhase::OuterCollision);
                engine_->stream_commit_pass();
            }
            break;
        case StepStage::ApplyBoundary:
            // Post-stream boundaries run after every block finished gather and
            // the cut-link wall pass.  Each boundary sweep only reads and
            // writes its own block's next layer; a sweep that reads a
            // neighbour's next layer would need halo exchange before this
            // phase, otherwise multi-block ordering differs from the serial
            // path.
            run_sweeps(boundary_sweeps_, SweepPhase::Boundary);
            engine_->commit_force();
            break;
        case StepStage::EvaluateMoments:
            run_sweeps(post_collision_sweeps_, SweepPhase::PostCollision);
            break;
        case StepStage::Swap:
            // Verify the produced buffer before flipping current() so a
            // diverged step is never published to observers.
            last_step_committed_ = next_state_finite();
            if (last_step_committed_) {
                engine_->swap_stage();
            }
            break;
        case StepStage::Update:
            for (StepStage s : schedule_.stages()) {
                execute(s, nodes, parity);
            }
            break;
        default:
            throw std::invalid_argument(
                "MomentScheme: unsupported step stage");
        }
    }

    engine_t &engine() { return *engine_; }
    const engine_t &engine() const { return *engine_; }

private:
    void run_sweeps(const std::vector<NamedSweep> &sweeps, SweepPhase phase)
    {
        pipeline::ScopedPhaseTimer phase_timer(perf_registry_, phase);
        const core::Index step = static_cast<core::Index>(engine_->step_index());
        const int parity = current_parity();
        for (const auto &entry : sweeps) {
            // 设备已实现的条件不在宿主上重跑：宿主层此时可能整层过期。
            if (entry.device_handled && engine_->uses_gpu())
                continue;
            pipeline::ScopedSweepTimer sweep_timer(perf_registry_,
                                                   entry.perf_id);
            entry.sweep->execute(parity, step);
        }
    }

    bool next_state_finite() const {
        const std::size_t n_blocks = engine_->num_local_blocks();
        for (std::size_t b = 0; b < n_blocks; ++b) {
            auto &block = engine_->block(static_cast<int>(b));
            const auto nxt = block.next_view();
            bool finite = true;
            // Only cells inside the block interior belong to this block's
            // produced layer.  Ghost cells keep values from an earlier step,
            // and a rejected attempt could leave them non-finite; checking
            // them would reject a valid step for data that is never published.
            const domain::GridGeometry memory_grid(block.block_domain.nx(), block.block_domain.ny(),
                                                   block.block_domain.nz());
            const domain::BlockGeometry geometry(block.block_domain, memory_grid);
            geometry.for_each_inner_cell(
                [&](const core::LatticeIndex &, const core::LatticeIndex &, core::Index i)
                {
                    if (finite && !std::isfinite(nxt.rho(i)))
                    {
                        finite = false;
                    }
                });
            if (!finite)
            {
                return false;
            }
        }
        return true;
    }

    std::unique_ptr<engine_t> engine_;
    pipeline::PerformanceRegistry &perf_registry_;
    core::StepSchedule schedule_;
    std::vector<NamedSweep> pre_collision_sweeps_;
    std::vector<NamedSweep> boundary_sweeps_;
    std::vector<NamedSweep> post_collision_sweeps_;
    bool last_step_committed_ = true;
};

} // namespace opencal::scheme
