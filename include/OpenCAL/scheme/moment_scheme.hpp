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

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/backend/moment_gpu.hpp>
#include <OpenCAL/boundaries/moment/boundaries.hpp>
#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/boundaries/moment/cut_link_wall.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/performance_timer.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/force_accumulator.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/interfaces/IForceFieldHost.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/interfaces/ISweepHost.hpp>
#include <OpenCAL/representation/moment/state.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/scheme/moment_block.hpp>
#include <OpenCAL/scheme/sweep_scheduler.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace opencal::scheme
{

    /// Communication strategy for a decomposed moment grid.
    ///
    /// 设备后端参与 halo 交换的入口。交换策略只持有拓扑与传输层，设备状态
    /// 归各块自己的设备引擎；策略把每个发送/接收列表交给这里，由具体后端
    /// 在设备层完成打包、解包与缓存刷新，避免宿主层在两次同步之间被当成
    /// 权威数据读出旧一步的值。
    class IMomentDeviceHalo : public core::IDeviceHaloBuffers
    {
      public:
        virtual ~IMomentDeviceHalo() = default;

        /// 把本地块 `block_index` 的 `count` 个节点按 halo 载荷布局打包进
        /// 宿主缓冲 `buffer`（长度 count * payload_size）。
        virtual void pack_block_halo(int block_index, const core::Index *nodes, core::Index count,
                                     core::real_t *buffer) = 0;

        /// 把宿主缓冲 `buffer` 写进本地块 `block_index` 的 `count` 个 ghost
        /// 节点，并刷新它们的项缓存。
        virtual void unpack_block_halo(int block_index, const core::Index *nodes, core::Index count,
                                       const core::real_t *buffer) = 0;

        /// 直接对设备缓冲打包/解包本地块 `block_index` 的节点。
        virtual void pack_block_halo_device(int /*block_index*/, const core::Index * /*nodes*/,
                                            core::Index /*count*/, void * /*device_buffer*/)
        {
            throw std::logic_error("IMomentDeviceHalo: device buffers are not supported");
        }
        virtual void unpack_block_halo_device(int /*block_index*/, const core::Index * /*nodes*/,
                                              core::Index /*count*/, const void * /*device_buffer*/)
        {
            throw std::logic_error("IMomentDeviceHalo: device buffers are not supported");
        }
    };

    /// The exchange runs between stage I (which caches the post-collision Pi)
    /// and stage II (which gathers from neighbours).  A serial run has no
    /// strategy and skips both hooks.
    template <typename Lattice, class MacroT, class PiT, class SgsModel> class IMomentHalo
    {
      public:
        using block_t = opencal::pipeline::MomentBlock<Lattice, MacroT, PiT, SgsModel>;

        virtual ~IMomentHalo() = default;

        /// `device` 非空时所有打包/解包都经它路由到设备状态；为空时按宿主
        /// 层交换。begin 只打包并投递异步收发，不等待完成。
        virtual void begin(std::vector<std::unique_ptr<block_t>> &blocks,
                           IMomentDeviceHalo *device = nullptr, int parity = 0) = 0;

        /// 等待 begin 投递的收发完成并解包 ghost 节点，随后同步同 rank 拷贝。
        virtual void end(std::vector<std::unique_ptr<block_t>> &blocks,
                         IMomentDeviceHalo *device = nullptr) = 0;

        /// 设备后端挂载完成后的冷路径准备入口。交换层可据此预分配设备缓冲；
        /// 无法提供设备缓冲时保持宿主中转路径。
        virtual void prepare_device(IMomentDeviceHalo * /*device*/)
        {
        }

        virtual void reduce_force(domain::ForceAccumulator<Lattice::D> &force) = 0;
    };

    template <typename Lattice = core::lattice::D2Q9, class MacroT = core::real_t,
              class PiT = core::real_t, class SgsModel = opencal::dynamics::relaxation::NoSgs>
    class HOMEEngine : public IMomentDeviceHalo
    {
      public:
        static constexpr int dim = Lattice::D;

        using kernel_t =
            opencal::dynamics::relaxation::MomentRelaxationKernel<Lattice, MacroT, PiT, SgsModel>;
        using grid_t = typename kernel_t::Grid;
        using storage_t = opencal::representation::moment::MomentStorage<dim, MacroT, PiT>;
        using view_t = opencal::representation::moment::MomentView<dim, MacroT, PiT>;
        using boundary_t = boundaries::moment::MomentBoundaryCondition<dim, MacroT, PiT>;
        using context_t = boundaries::moment::BoundaryContext<dim, MacroT, PiT>;
        using accumulator_t = domain::ForceAccumulator<dim>;
        using block_t = opencal::pipeline::MomentBlock<Lattice, MacroT, PiT, SgsModel>;
        using halo_t = IMomentHalo<Lattice, MacroT, PiT, SgsModel>;

        // ── construction ────────────────────────────────────────────────────

        /// Serial / single-block construction (zero halo).
        HOMEEngine(grid_t grid, core::span<const std::uint8_t> solid,
                   core::span<const core::SurfaceData> links, core::real_t omega,
                   domain::ForceReference<dim> reference = {}, SgsModel sgs = {},
                   BackendKind backend = BackendKind::CpuSerial)
            : HOMEEngine(grid, solid, links, std::make_shared<storage_t>(grid.num_nodes()), omega,
                         reference, sgs, backend)
        {
        }

        /// Same, with storage supplied by a state factory.  The block then
        /// advances the shared buffers instead of allocating its own state,
        /// which is what lets a model's declaration own the storage.
        HOMEEngine(grid_t grid, core::span<const std::uint8_t> solid,
                   core::span<const core::SurfaceData> links, std::shared_ptr<storage_t> storage,
                   core::real_t omega, domain::ForceReference<dim> reference = {},
                   SgsModel sgs = {}, BackendKind backend = BackendKind::CpuSerial)
            : grid_spec_(spec_from_grid(grid)), backend_(backend), omega_(omega), force_(reference)
        {
            std::vector<std::uint8_t> solid_copy(solid.begin(), solid.end());
            std::vector<core::SurfaceData> link_copy(links.begin(), links.end());
            domain::BlockDomain domain(0, grid.nx, grid.ny, grid.nz,
                                       /*halo=*/0, 0, 0);
            blocks_.push_back(std::make_unique<block_t>(std::move(domain), grid,
                                                        std::move(solid_copy), std::move(link_copy),
                                                        std::move(storage), omega, sgs));
            force_.resize_zones(blocks_.front()->wall_force.num_zones());
            init_gpu_block_slots();
            block_force_fields_.assign(blocks_.size(), domain::ForceView{});
        }

        /// Decomposed construction: the caller supplies halo-padded blocks and
        /// the communication strategy (nullptr for pure local blocks).
        HOMEEngine(GridSpec grid_spec, std::vector<std::unique_ptr<block_t>> blocks,
                   std::unique_ptr<halo_t> halo, core::real_t omega,
                   domain::ForceReference<dim> reference = {},
                   BackendKind backend = BackendKind::CpuSerial)
            : grid_spec_(grid_spec), blocks_(std::move(blocks)), gpu_blocks_(),
              halo_(std::move(halo)), backend_(backend), omega_(omega), force_(reference)
        {
            if (blocks_.empty())
                throw std::invalid_argument("HOMEEngine: a decomposition needs at least one block");
            std::size_t zones = 0;
            for (const auto &block : blocks_)
                zones = std::max(zones, block->wall_force.num_zones());
            force_.resize_zones(zones);
            init_gpu_block_slots();
            block_force_fields_.assign(blocks_.size(), domain::ForceView{});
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
            clear_force_fields();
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
            gather_full_pass();
            cut_link_wall_pass();
        }

        /// Interior gather pass: pulls only nodes whose source stencil lies
        /// inside the local block memory, so it may run between BeginHalo and
        /// EndHalo while the ghost values are still in flight.  On the device
        /// this launches tile_phase=1 (interior tiles only).
        void gather_interior_pass()
        {
            if (uses_gpu())
            {
                host_sync_valid_ = false;
                for (std::size_t local_block_index = 0; local_block_index < gpu_blocks_.size();
                     ++local_block_index)
                    gpu_blocks_[local_block_index]->engine->gather_interior();
                return;
            }
            for (auto &block : blocks_)
            {
                auto cur = block->current_view();
                auto nxt = block->next_view();
                block->kernel->stage_ii_gather(cur, nxt, block->interior_update_nodes, backend_,
                                               /*brick_phase=*/1);
            }
        }

        /// Full gather over every owned node.  Used by the fused
        /// collide/stream entry and by the device gather launch.
        void gather_full_pass()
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
                    gpu_zone_velocity_.assign(block.zone_wall_velocity.size(),
                                              std::array<core::real_t, 3>{core::real_t(0),
                                                                          core::real_t(0),
                                                                          core::real_t(0)});
                    for (std::size_t z = 0; z < gpu_zone_velocity_.size(); ++z)
                    {
                        for (int d = 0; d < dim; ++d)
                            gpu_zone_velocity_[z][static_cast<std::size_t>(d)] =
                                block.zone_wall_velocity[z][static_cast<std::size_t>(d)];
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
                block->kernel->stage_ii_gather(cur, nxt, block->update_nodes, backend_);
            }
        }

        /// Outer gather stage: runs after EndHalo and only visits nodes that
        /// read ghost values.  The interior subset already ran in
        /// gather_interior_pass on both CPU and GPU.
        void gather_pass()
        {
            if (uses_gpu())
            {
                host_sync_valid_ = false;
                for (std::size_t local_block_index = 0; local_block_index < gpu_blocks_.size();
                     ++local_block_index)
                {
                    auto &gb = *gpu_blocks_[local_block_index];
                    const auto &block = *blocks_[local_block_index];
                    gpu_zone_velocity_.assign(block.zone_wall_velocity.size(),
                                              std::array<core::real_t, 3>{core::real_t(0),
                                                                          core::real_t(0),
                                                                          core::real_t(0)});
                    for (std::size_t z = 0; z < gpu_zone_velocity_.size(); ++z)
                    {
                        for (int d = 0; d < dim; ++d)
                            gpu_zone_velocity_[z][static_cast<std::size_t>(d)] =
                                block.zone_wall_velocity[z][static_cast<std::size_t>(d)];
                    }
                    gb.engine->set_zone_wall_velocity(gpu_zone_velocity_);

                    if (gpu_patches_dirty_[local_block_index])
                    {
                        gb.engine->set_patches(gpu_patches_[local_block_index]);
                        gpu_patches_dirty_[local_block_index] = false;
                    }

                    gb.engine->gather_boundary();
                    gb.engine->download_next();
                }
                return;
            }
            for (auto &block : blocks_)
            {
                auto cur = block->current_view();
                auto nxt = block->next_view();
                // Boundary bricks may hold local-stencil nodes as well as
                // outer ones; the whole brick waits for EndHalo and gathers
                // every owned node in it, so no node is missed and no brick is
                // rebuilt twice.
                block->kernel->stage_ii_gather(cur, nxt, block->update_nodes, backend_,
                                               /*brick_phase=*/2);
            }
        }

        /// Sparse cut-link wall correction after the gather pass.
        void cut_link_wall_pass()
        {
            if (uses_gpu())
                return;
            for (auto &block : blocks_)
            {
                auto cur = block->current_view();
                auto nxt = block->next_view();
                boundaries::moment::apply_cut_link_wall(*block->kernel, cur, nxt, block->links,
                                                        block->solid, block->zone_wall_velocity,
                                                        block->wall_force);
            }
        }

        /// Reduces wall-force contributions into the accumulator.  Runs after
        /// the post-stream boundary stage, the last producer of wall data.
        void commit_force()
        {
            collect_force();
        }

        /// Starts packing post-collision moments and posting asynchronous
        /// transfers; a serial run has no strategy and skips the hook.
        void exchange_begin(int parity = 0)
        {
            if (halo_)
                halo_->begin(blocks_, uses_gpu() ? this : nullptr, parity);
        }

        /// Connect the engine's step hooks and halo callbacks to the shared
        /// scheduler so the scheme never invokes them directly.
        void attach_scheduler(pipeline::SweepScheduler &scheduler)
        {
            scheduler.set_reconstruct_hook([this]() { begin_step(); });
            scheduler.set_boundary_done_hook([this]() { commit_force(); });
            scheduler.set_swap_hook([this]() { swap_stage(); });
            scheduler.set_halo_exchange([this](int parity) { exchange_begin(parity); },
                                        [this]() { exchange_end(); });
        }

        /// Waits for the transfers started by exchange_begin and unpacks the
        /// ghost layers; a serial run skips the hook.
        void exchange_end()
        {
            if (halo_)
                halo_->end(blocks_, uses_gpu() ? this : nullptr);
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

        std::uint64_t step_index() const
        {
            return step_;
        }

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
                throw std::logic_error("HOMEEngine: no local block to report a current layer");
            const int parity = blocks_.front()->storage->current_index();
            for (std::size_t b = 1; b < blocks_.size(); ++b)
            {
                if (blocks_[b]->storage->current_index() != parity)
                    throw std::logic_error(
                        "HOMEEngine: local blocks disagree on the current layer");
            }
            return parity;
        }

        core::real_t omega() const
        {
            return omega_;
        }

        /// Runtime switch of the node-local execution policy.  The time loop,
        /// the MPI strategy and the kernel never name a concrete policy.
        void set_backend(BackendKind kind)
        {
            backend_ = kind;
        }
        BackendKind backend() const
        {
            return backend_;
        }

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

        /// Bind a per-node force field to one local block.  Both the host kernel
        /// and the device engine read this field; the device uploads the host
        /// values on every collide pass because PreCollision sweeps (IBM) update
        /// them before collision.
        void set_force_field(int block_index, domain::ForceView field)
        {
            auto &block = block_at(block_index);
            block.kernel->set_force_field(field.fx_data(), field.fy_data(), field.fz_data());
            block_force_fields_[static_cast<std::size_t>(block_index)] = field;
            if (uses_gpu())
            {
                auto &gb = *gpu_blocks_[static_cast<std::size_t>(block_index)];
                if (field.fx_data() != nullptr)
                {
                    if (!gb.engine->set_force_field(field.fx_data(), field.fy_data(),
                                                    field.fz_data(), field.component_stride()))
                        throw std::logic_error(
                            "HOMEEngine: the device moment engine rejected the per-node force "
                            "field");
                }
                else
                    gb.engine->clear_force_field();
            }
        }

        const grid_t &grid() const
        {
            return blocks_.front()->grid;
        }
        const GridSpec &grid_spec() const
        {
            return grid_spec_;
        }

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
        /// subset or when the build has no CUDA backend.
        bool enable_gpu(std::string &error)
        {
            static_assert(std::is_same_v<MacroT, core::real_t> && std::is_same_v<PiT, core::real_t>,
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

            std::vector<std::unique_ptr<GpuBlockState>> built;
            built.reserve(blocks_.size());
            for (std::size_t local_block_index = 0; local_block_index < blocks_.size();
                 ++local_block_index)
            {
                auto &block = *blocks_[local_block_index];
                // 逐节点体力场现在由设备内核按节点读取；已绑定的块在挂载后
                // 立即登记到对应设备引擎。
                // 松弛规则：设备内核只实现 BGK 与 CentralMoment；Cumulant
                // 需要完整的矩变换链，在这里明确拒绝。
                const std::string collision_name = block.kernel->collision_name();
                backend::MomentGpuCollision kind;
                if (collision_name == "BGK")
                    kind = backend::MomentGpuCollision::Bgk;
                else if (collision_name == "CentralMoment")
                    kind = backend::MomentGpuCollision::CentralMoment;
                else if (collision_name == "Cumulant")
                    kind = backend::MomentGpuCollision::Cumulant;
                else
                {
                    error = "block " + std::to_string(block.block_domain.block_id()) +
                            ": the device moment kernel does not implement the '" + collision_name +
                            "' collision yet; use BGK or CentralMoment";
                    return false;
                }

                auto &storage = *block.storage;
                if (storage.current().macro.padded_nodes() != storage.current().pi.padded_nodes() ||
                    storage.current().macro.num_nodes() != storage.current().pi.num_nodes())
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
                    config.transform.origin_x = 0;
                    config.transform.origin_y = 0;
                    config.transform.origin_z = 0;
                    config.transform.halo_x = 0;
                    config.transform.halo_y = 0;
                    config.transform.halo_z = 0;
                    config.transform.global_nx = block.grid.nx;
                    config.transform.global_ny = block.grid.ny;
                    config.transform.global_nz = block.grid.nz;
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
                config.reconstruction_order = block.kernel->reconstruction_order();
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
                config.solid = block.solid.empty() ? nullptr : block.solid.data();
                const auto &owned = block.kernel->owned_mask();
                config.owned = owned.empty() ? nullptr : owned.data();
                config.links = block.links.empty() ? nullptr : block.links.data();
                config.num_links = block.links.size();

                auto gb = std::make_unique<GpuBlockState>();
                gb->force_zones = static_cast<int>(block.wall_force.num_zones());
                gb->force_records.assign(static_cast<std::size_t>(1 + gb->force_zones) *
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

                gb->engine = backend::make_moment_gpu_engine(config, layers, error);
                if (!gb->engine)
                    return false;
                // 设备引擎默认停在 0 层；挂载时宿主可能已在另一层，层号
                // 不对齐会让首次上传与碰撞读写错层并覆盖恢复出的权威状态。
                gb->engine->set_parity(storage.current_index());
                const domain::ForceView &bound_field = block_force_fields_[local_block_index];
                if (bound_field.fx_data() != nullptr &&
                    !gb->engine->set_force_field(bound_field.fx_data(), bound_field.fy_data(),
                                                 bound_field.fz_data(),
                                                 bound_field.component_stride()))
                {
                    error = "block " + std::to_string(block.block_domain.block_id()) +
                            ": the device moment engine rejected the per-node force field";
                    return false;
                }
                built.push_back(std::move(gb));
            }

            gpu_blocks_ = std::move(built);
            backend_ = BackendKind::Cuda;
            gpu_host_dirty_ = true; // 宿主状态此刻是权威
            host_sync_valid_ = false;
            if (halo_)
                halo_->prepare_device(this);
            return true;
        }

        bool uses_gpu() const
        {
            return !gpu_blocks_.empty();
        }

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
        void pack_block_halo(int block_index, const core::Index *nodes, core::Index count,
                             core::real_t *buffer) override
        {
            gpu_engine_at(block_index).pack_halo(nodes, count, buffer);
        }

        void unpack_block_halo(int block_index, const core::Index *nodes, core::Index count,
                               const core::real_t *buffer) override
        {
            gpu_engine_at(block_index).unpack_halo(nodes, count, buffer);
        }

        bool supports_device_buffers() const override
        {
            if (gpu_blocks_.empty())
                return false;
            for (const auto &gb : gpu_blocks_)
                if (!gb->engine->supports_device_buffers())
                    return false;
            return true;
        }

        void *allocate_device_buffer(std::size_t bytes) override
        {
            if (gpu_blocks_.empty())
                return nullptr;
            return gpu_blocks_.front()->engine->allocate_device_buffer(bytes);
        }

        void free_device_buffer(void *buffer) override
        {
            if (!gpu_blocks_.empty() && buffer != nullptr)
                gpu_blocks_.front()->engine->free_device_buffer(buffer);
        }

        void upload_device_bytes(void *device_destination, const void *host_source,
                                 std::size_t bytes) override
        {
            if (!gpu_blocks_.empty())
                gpu_blocks_.front()->engine->upload_device_bytes(device_destination, host_source,
                                                                 bytes);
        }

        void download_device_bytes(void *host_destination, const void *device_source,
                                   std::size_t bytes) override
        {
            if (!gpu_blocks_.empty())
                gpu_blocks_.front()->engine->download_device_bytes(host_destination, device_source,
                                                                   bytes);
        }

        void pack_block_halo_device(int block_index, const core::Index *nodes, core::Index count,
                                    void *device_buffer) override
        {
            gpu_engine_at(block_index).pack_block_halo_device(nodes, count, device_buffer);
        }

        void unpack_block_halo_device(int block_index, const core::Index *nodes, core::Index count,
                                      const void *device_buffer) override
        {
            gpu_engine_at(block_index).unpack_block_halo_device(nodes, count, device_buffer);
        }

        void synchronize_halo_streams() override
        {
            for (auto &gb : gpu_blocks_)
                gb->engine->synchronize_halo_streams();
        }

        /// 追加一批非周期面补丁（MomentScheme::add_boundary 逐 zone 调用）。
        /// 补丁只是节点列表，注册完之后不再变化；置脏标记让下一段 stream
        /// 下发一次。CPU 路径上这些条目没有任何作用。
        void add_gpu_patches(int block_index, const std::vector<backend::MomentGpuPatch> &patches)
        {
            if (patches.empty())
                return;
            if (block_index < 0 || static_cast<std::size_t>(block_index) >= gpu_patches_.size())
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
        void set_host_sync(host_sync_fn fn)
        {
            host_sync_ = std::move(fn);
        }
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
                    if (host_sync_valid_ && host_sync_step_ == step_ && host_sync_parity_ == parity)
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

        storage_t &storage()
        {
            return *blocks_.front()->storage;
        }
        const storage_t &storage() const
        {
            return *blocks_.front()->storage;
        }

        kernel_t &kernel()
        {
            return *blocks_.front()->kernel;
        }
        const kernel_t &kernel() const
        {
            return *blocks_.front()->kernel;
        }

        accumulator_t &force()
        {
            return force_;
        }
        const accumulator_t &force() const
        {
            return force_;
        }

        const std::vector<core::Index> &interior_nodes() const
        {
            return blocks_.front()->update_nodes;
        }

        std::size_t num_local_blocks() const
        {
            return blocks_.size();
        }

        block_t &block(int index)
        {
            return block_at(index);
        }
        const block_t &block(int index) const
        {
            return block_at(index);
        }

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
        template <class Init> void initialize(Init init, core::real_t ghost_rho = core::real_t(1))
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
        template <class Fn> void for_each_inner(Fn fn)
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
            if (block_index < 0 || static_cast<std::size_t>(block_index) >= gpu_blocks_.size())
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

        void clear_force_fields()
        {
            for (auto &field : block_force_fields_)
            {
                if (field.num_nodes() == 0)
                    continue;
                std::fill_n(field.fx_data(), field.num_nodes(), core::real_t(0));
                std::fill_n(field.fy_data(), field.num_nodes(), core::real_t(0));
                std::fill_n(field.fz_data(), field.num_nodes(), core::real_t(0));
            }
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
                    const auto pressure_v = block->wall_force.zone_pressure_force(zone);
                    const auto viscous_v = block->wall_force.zone_viscous_force(zone);
                    auto moment = block->wall_force.zone_moment(zone);

                    std::array<core::real_t, 3> f3{core::real_t(0), core::real_t(0),
                                                   core::real_t(0)};
                    for (int d = 0; d < dim; ++d)
                        f3[static_cast<std::size_t>(d)] = force_v[d];

                    const core::real_t mx =
                        moment[0] + core::real_t(ry) * f3[2] - core::real_t(rz) * f3[1];
                    const core::real_t my =
                        moment[1] + core::real_t(rz) * f3[0] - core::real_t(rx) * f3[2];
                    const core::real_t mz =
                        moment[2] + core::real_t(rx) * f3[1] - core::real_t(ry) * f3[0];

                    force_.add_zone(zone, force_v, pressure_v, viscous_v, {mx, my, mz});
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
        std::vector<domain::ForceView> block_force_fields_;
        /// 每个本地块一个设备引擎；为空表示纯 CPU。声明在 halo_ 之前，
        /// 使 halo 策略先于设备引擎析构，交换层可以在析构时归还设备缓冲。
        std::vector<std::unique_ptr<GpuBlockState>> gpu_blocks_;
        std::unique_ptr<halo_t> halo_;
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

    namespace detail
    {

        /// Rebuild the per-step boundary context from the block's current layers.
        /// Views are layer-bound, so the context never outlives one execute() call.
        template <typename Block>
        typename Block::boundary_context_t make_moment_boundary_context(Block &block,
                                                                        core::Index step)
        {
            return typename Block::boundary_context_t{block.current_view(), block.next_view(),
                                                      core::real_t(1), block.omega,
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
    class MomentPreStreamBoundarySweep final : public core::ISweep
    {
      public:
        using engine_t = HOMEEngine<Lattice, MacroT, PiT, SgsModel>;
        using block_t = pipeline::MomentBlock<Lattice, MacroT, PiT, SgsModel>;
        using condition_t = typename block_t::boundary_condition_t;

        MomentPreStreamBoundarySweep(engine_t &engine, block_t &block,
                                     std::shared_ptr<condition_t> boundary, bool device_handled)
            : engine_(&engine), block_(block), boundary_(std::move(boundary)),
              device_handled_(device_handled)
        {
            if (!boundary_)
                throw std::invalid_argument(
                    "MomentPreStreamBoundarySweep: boundary must not be null");
        }

        void execute(const core::StepContext &context) override
        {
            if (device_handled_ && engine_->uses_gpu())
                return;
            auto boundary_context = detail::make_moment_boundary_context(block_, context.step);
            boundary_->apply(StepStage::Reconstruct, boundary_context);
        }

      private:
        engine_t *engine_;
        block_t &block_;
        std::shared_ptr<condition_t> boundary_;
        bool device_handled_ = false;
    };

    /**
     * @brief Moment boundary contribution at the post-stream stage.
     *
     * Runs after gather and the sparse cut-link wall correction, before the wall
     * force is reduced.
     */
    template <typename Lattice, class MacroT, class PiT, class SgsModel>
    class MomentPostStreamBoundarySweep final : public core::ISweep
    {
      public:
        using engine_t = HOMEEngine<Lattice, MacroT, PiT, SgsModel>;
        using block_t = pipeline::MomentBlock<Lattice, MacroT, PiT, SgsModel>;
        using condition_t = typename block_t::boundary_condition_t;

        MomentPostStreamBoundarySweep(engine_t &engine, block_t &block,
                                      std::shared_ptr<condition_t> boundary, bool device_handled)
            : engine_(&engine), block_(block), boundary_(std::move(boundary)),
              device_handled_(device_handled)
        {
            if (!boundary_)
                throw std::invalid_argument(
                    "MomentPostStreamBoundarySweep: boundary must not be null");
        }

        void execute(const core::StepContext &context) override
        {
            if (device_handled_ && engine_->uses_gpu())
                return;
            auto boundary_context = detail::make_moment_boundary_context(block_, context.step);
            boundary_->apply(StepStage::ApplyBoundary, boundary_context);
        }

      private:
        engine_t *engine_;
        block_t &block_;
        std::shared_ptr<condition_t> boundary_;
        bool device_handled_ = false;
    };

    /// Stage I collision sweep: advances every local block through the fused
    /// collide/emit pass that the moment kernel exposes.
    template <typename Lattice, class MacroT, class PiT, class SgsModel>
    class MomentCollideSweep final : public core::ISweep
    {
      public:
        using engine_t = HOMEEngine<Lattice, MacroT, PiT, SgsModel>;

        explicit MomentCollideSweep(engine_t &engine) : engine_(&engine)
        {
        }

        void execute(const core::StepContext & /*context*/) override
        {
            engine_->collide_emit_pass();
        }

      private:
        engine_t *engine_;
    };

    /// Stage II gather sweep: pulls post-collision moments from fluid neighbours.
    /// On the device the cut-link wall correction is fused into this launch.
    template <typename Lattice, class MacroT, class PiT, class SgsModel>
    class MomentGatherSweep final : public core::ISweep
    {
      public:
        using engine_t = HOMEEngine<Lattice, MacroT, PiT, SgsModel>;

        explicit MomentGatherSweep(engine_t &engine) : engine_(&engine)
        {
        }

        void execute(const core::StepContext & /*context*/) override
        {
            engine_->gather_pass();
        }

      private:
        engine_t *engine_;
    };

    /// Interior gather sweep: runs between BeginHalo and EndHalo on both CPU
    /// (brick_phase=1) and GPU (tile_phase=1) for nodes whose source stencil
    /// needs no ghost values.
    template <typename Lattice, class MacroT, class PiT, class SgsModel>
    class MomentInteriorGatherSweep final : public core::ISweep
    {
      public:
        using engine_t = HOMEEngine<Lattice, MacroT, PiT, SgsModel>;

        explicit MomentInteriorGatherSweep(engine_t &engine) : engine_(&engine)
        {
        }

        void execute(const core::StepContext & /*context*/) override
        {
            engine_->gather_interior_pass();
        }

      private:
        engine_t *engine_;
    };

    /// Sparse cut-link wall correction sweep.  The device gather kernel already
    /// applies it, so this host sweep only runs on the CPU path.
    template <typename Lattice, class MacroT, class PiT, class SgsModel>
    class MomentCutLinkWallSweep final : public core::ISweep
    {
      public:
        using engine_t = HOMEEngine<Lattice, MacroT, PiT, SgsModel>;

        explicit MomentCutLinkWallSweep(engine_t &engine) : engine_(&engine)
        {
        }

        void execute(const core::StepContext & /*context*/) override
        {
            engine_->cut_link_wall_pass();
        }

      private:
        engine_t *engine_;
    };

    /// Reports a non-finite produced density as a stability mask so the scheme's
    /// commit decision goes through the shared collective stability check.
    template <typename Lattice, class MacroT, class PiT, class SgsModel>
    class MomentStateStabilitySweep final : public core::IStabilitySweep
    {
      public:
        using engine_t = HOMEEngine<Lattice, MacroT, PiT, SgsModel>;

        explicit MomentStateStabilitySweep(engine_t &engine) : engine_(&engine)
        {
        }

        void execute(const core::StepContext & /*context*/) override
        {
        }

        std::uint64_t last_error_mask() const override
        {
            if (engine_->uses_gpu())
                return engine_->gpu_diverged() ? dynamics::relaxation::ERR_NAN_DENSITY : 0;

            const std::size_t block_count = engine_->num_local_blocks();
            for (std::size_t local_block_index = 0; local_block_index < block_count;
                 ++local_block_index)
            {
                auto &block = engine_->block(static_cast<int>(local_block_index));
                const auto next = block.next_view();
                bool finite = true;
                // Only cells inside the block interior belong to this block's
                // produced layer.  Ghost cells keep values from an earlier step,
                // and a rejected attempt could leave them non-finite; checking
                // them would reject a valid step for data that is never published.
                const domain::GridGeometry memory_grid(
                    block.block_domain.nx(), block.block_domain.ny(), block.block_domain.nz());
                const domain::BlockGeometry geometry(block.block_domain, memory_grid);
                geometry.for_each_inner_cell(
                    [&](const core::LatticeIndex &, const core::LatticeIndex &, core::Index node)
                    {
                        if (finite && !std::isfinite(next.rho(node)))
                            finite = false;
                    });
                if (!finite)
                    return dynamics::relaxation::ERR_NAN_DENSITY;
            }
            return 0;
        }

        void reset_error_mask() override
        {
        }

      private:
        engine_t *engine_;
    };

    /**
     * @brief Moment update expressed as the logical stage schedule.
     *
     * Owns the HOME stage order and maps each StepStage to the
     * engine's stage operations so pipeline types stay free of StepSchedule
     * orchestration.
     */
    template <typename Lattice = core::lattice::D2Q9, class MacroT = core::real_t,
              class PiT = core::real_t, class SgsModel = opencal::dynamics::relaxation::NoSgs>
    class MomentScheme final : public core::IStepScheme, public ISweepHost, public IForceFieldHost
    {
      public:
        using engine_t = HOMEEngine<Lattice, MacroT, PiT, SgsModel>;
        using labeled_sweep_t = pipeline::SweepScheduler::LabeledSweep;

        MomentScheme(std::unique_ptr<engine_t> engine, pipeline::PerformanceRegistry &perf)
            : engine_(std::move(engine)), schedule_(default_schedule()), scheduler_(perf)
        {
            if (!engine_)
            {
                throw std::invalid_argument("MomentScheme: engine must not be null");
            }

            engine_->attach_scheduler(scheduler_);
            scheduler_.set_update_hook(
                [this](const core::StepContext &context)
                {
                    for (StepStage stage : schedule_.stages())
                        scheduler_.execute(stage, context);
                });

            register_internal_sweep(
                SweepPhase::InnerCollision,
                std::make_shared<MomentCollideSweep<Lattice, MacroT, PiT, SgsModel>>(*engine_),
                "moment:collide");
            register_internal_sweep(
                SweepPhase::InteriorStream,
                std::make_shared<MomentInteriorGatherSweep<Lattice, MacroT, PiT, SgsModel>>(
                    *engine_),
                "moment:gather_interior");
            register_internal_sweep(
                SweepPhase::OuterCollision,
                std::make_shared<MomentGatherSweep<Lattice, MacroT, PiT, SgsModel>>(*engine_),
                "moment:gather");
            register_internal_sweep(
                SweepPhase::Boundary,
                std::make_shared<MomentCutLinkWallSweep<Lattice, MacroT, PiT, SgsModel>>(*engine_),
                "moment:cut_link_wall");
            register_internal_sweep(
                SweepPhase::PostCollision,
                std::make_shared<MomentStateStabilitySweep<Lattice, MacroT, PiT, SgsModel>>(
                    *engine_),
                "moment:state_finite");
        }

        // ── sweep assembly ──────────────────────────────────────────────────

        /// All representation-neutral phases map onto the scheme's sweeps; the
        /// scheduler resolves the concrete phase bucket.
        bool add_sweep(SweepPhase phase, std::shared_ptr<core::ISweep> sweep,
                       std::string label = {}) override
        {
            return scheduler_.add_sweep(phase, std::move(sweep), std::move(label));
        }

        const std::vector<labeled_sweep_t> &sweeps_for(SweepPhase phase) const
        {
            return scheduler_.sweeps_for(phase);
        }

        /// 逐节点体力场绑定（IBM 等 PreCollision 扫部写入，碰撞阶段读取）。
        bool bind_force_field(int block_index, domain::ForceView field) override
        {
            if (block_index < 0 ||
                static_cast<std::size_t>(block_index) >= engine_->num_local_blocks())
                return false;
            engine_->set_force_field(block_index, field);
            return true;
        }

        // ── boundary registration ────────────────────────────────────────────

        void add_boundary(BoundaryKind kind, const boundaries::moment::BoundarySpec &spec)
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
            backend::MomentGpuPatch::Kind patch_kind = backend::MomentGpuPatch::VelocityInlet;
            const bool device_handled = backend::moment_gpu_patch_kind(kind, patch_kind);
            if (device_handled)
                append_gpu_patches(block_index, kind, spec);

            const std::string label = boundaries::boundary_kind_name(kind);
            const bool pre_ok = scheduler_.add_sweep(
                SweepPhase::PreCollision,
                std::make_shared<MomentPreStreamBoundarySweep<Lattice, MacroT, PiT, SgsModel>>(
                    *engine_, block, condition, device_handled),
                label);
            const bool post_ok = scheduler_.add_sweep(
                SweepPhase::Boundary,
                std::make_shared<MomentPostStreamBoundarySweep<Lattice, MacroT, PiT, SgsModel>>(
                    *engine_, block, condition, device_handled),
                label + ":post");
            if (!pre_ok || !post_ok)
                throw std::logic_error("MomentScheme: boundary sweep phase registration failed");
        }

        /// 把一个面条件摊成设备补丁条目。顺序与注册顺序一致，因此同一节点的多条
        /// 记录（理论上不该出现）在设备上的先后也与 CPU 的 sweep 顺序一致。
        void append_gpu_patches(int block_index, BoundaryKind kind,
                                const boundaries::moment::BoundarySpec &spec)
        {
            backend::MomentGpuPatch base;
            backend::MomentGpuPatch::Kind patch_kind = backend::MomentGpuPatch::VelocityInlet;
            if (!backend::moment_gpu_patch_kind(kind, patch_kind))
                throw std::logic_error("MomentScheme: boundary kind has no device patch");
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

        static const core::StepSchedule &default_schedule()
        {
            static const core::StepSchedule schedule{
                StepStage::Reconstruct,    StepStage::Collide,         StepStage::BeginHalo,
                StepStage::StreamInterior, StepStage::EndHalo,         StepStage::Stream,
                StepStage::ApplyBoundary,  StepStage::EvaluateMoments, StepStage::Swap};
            return schedule;
        }

        const core::StepSchedule &schedule() const override
        {
            return schedule_;
        }

        bool step_completed() const override
        {
            return scheduler_.step_completed();
        }

        /// The moment engine owns the counter that its Swap advances.
        core::Index step_index() const override
        {
            return static_cast<core::Index>(engine_->step_index());
        }

        int current_parity() const override
        {
            return engine_->current_parity();
        }

        void set_clock(core::Index step, int parity) override
        {
            engine_->set_step(static_cast<std::uint64_t>(step));
            engine_->set_current_parity(parity);
            scheduler_.clear_pending_stability();
        }

        void state_restored() override
        {
            engine_->mark_host_dirty();
        }

        void sync_host_state() override
        {
            engine_->sync_to_host();
        }

        std::uint64_t last_error_mask() const override
        {
            return scheduler_.last_error_mask();
        }

        bool flush_pending_stability() override
        {
            return scheduler_.flush_pending_stability();
        }
        bool stability_failed() const override
        {
            return scheduler_.stability_failed();
        }

        void set_crash_handler(std::function<void(std::uint64_t)> dump_fn)
        {
            scheduler_.set_crash_handler(std::move(dump_fn));
        }

        void set_rollback_handler(std::function<void()> rollback_fn)
        {
            scheduler_.set_rollback_handler(std::move(rollback_fn));
        }

        void set_stability_check_interval(core::Index interval)
        {
            scheduler_.set_stability_check_interval(interval);
        }

        void set_mpi_enabled(bool enabled)
        {
            scheduler_.set_mpi_enabled(enabled);
        }

        void execute(StepStage stage, const core::StepContext &context) override
        {
            scheduler_.execute(stage, context);
        }

        engine_t &engine()
        {
            return *engine_;
        }
        const engine_t &engine() const
        {
            return *engine_;
        }

      private:
        void register_internal_sweep(SweepPhase phase, std::shared_ptr<core::ISweep> sweep,
                                     std::string label)
        {
            if (!scheduler_.add_sweep(phase, std::move(sweep), std::move(label)))
                throw std::logic_error("MomentScheme: internal sweep phase registration failed");
        }

        std::unique_ptr<engine_t> engine_;
        core::StepSchedule schedule_;
        pipeline::SweepScheduler scheduler_;
    };

} // namespace opencal::scheme
