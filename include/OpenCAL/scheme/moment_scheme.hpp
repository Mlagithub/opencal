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
#include <OpenCAL/domain/force_accumulator.hpp>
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
    /// The exchange runs between stage I (which caches the post-collision Pi)
    /// and stage II (which gathers from neighbours).  A serial run has no
    /// strategy and skips both hooks.
    template <typename Lattice, class MacroT, class PiT, class SgsModel>
    class IMomentHalo
    {
    public:
        using block_t = opencal::pipeline::MomentBlock<Lattice, MacroT, PiT, SgsModel>;

        virtual ~IMomentHalo() = default;

        virtual void exchange(
            std::vector<std::unique_ptr<block_t>> &blocks) = 0;

        virtual void reduce_force(
            domain::ForceAccumulator<Lattice::D> &force) = 0;
    };

    template <typename Lattice = core::lattice::D2Q9,
              class MacroT = core::real_t, class PiT = core::real_t,
              class SgsModel = opencal::dynamics::relaxation::NoSgs>
    class HOMEEngine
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
            if (gpu_)
            {
                // 宿主持有最新状态（初始化、复位外力）时先上传一次，之后
                // 当前层一直留在设备上，热循环里没有逐步的 H2D。
                if (gpu_host_dirty_)
                {
                    gpu_->upload_current();
                    gpu_host_dirty_ = false;
                }
                gpu_->collide();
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
            if (gpu_)
            {
                // 移动壁速度可以在设备引擎挂上之后才注册（边界注册晚于
                // enable_gpu），所以每步同步一次；内容不变时不会真的传输。
                gpu_zone_velocity_.resize(
                    blocks_.front()->zone_wall_velocity.size());
                for (std::size_t z = 0; z < gpu_zone_velocity_.size(); ++z)
                {
                    for (int d = 0; d < dim; ++d)
                        gpu_zone_velocity_[z][static_cast<std::size_t>(d)] =
                            blocks_.front()
                                ->zone_wall_velocity[z][static_cast<std::size_t>(d)];
                }
                gpu_->set_zone_wall_velocity(gpu_zone_velocity_);

                // 非周期面补丁只在注册边界时变一次；这里按脏标记下发。
                if (gpu_patches_dirty_)
                {
                    gpu_->set_patches(gpu_patches_);
                    gpu_patches_dirty_ = false;
                }

                // 两段之外，gather 末尾还会跑 cut-link 壁面内核；download_next
                // 只取发散标志与壁面力，发散时才整体回写下一层。
                gpu_->gather();
                gpu_->download_next();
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
                halo_->exchange(blocks_);
        }

        /// Publishes the produced layer and advances the step counter.  This is
        /// the moment commit point: nothing reads the state before the scheme
        /// commits it.
        void swap_stage()
        {
            for (auto &block : blocks_)
                block->storage->swap();
            if (gpu_)
                gpu_->swap();
            ++step_;
        }

        // ── access ──────────────────────────────────────────────────────────

        std::uint64_t step_index() const { return step_; }

        /// Overwrite the published counter when a snapshot supplies it.
        void set_step(std::uint64_t step) { step_ = step; }

        /// The host layers were rewritten, so a device backend must re-upload.
        void mark_host_dirty()
        {
            if (gpu_)
                gpu_host_dirty_ = true;
        }

        core::real_t omega() const { return omega_; }

        /// Runtime switch of the node-local execution policy.  The time loop,
        /// the MPI strategy and the kernel never name a concrete policy.
        void set_backend(BackendKind kind) { backend_ = kind; }
        BackendKind backend() const { return backend_; }

        /// Uniform body force forwarded to every block kernel.
        void set_body_force(const std::array<core::real_t, dim> &force)
        {
            for (auto &block : blocks_)
                block->kernel->set_body_force(force);
            if (gpu_)
            {
                // 外力按值传给每次 launch，不需要重新上传网格。
                std::array<core::real_t, 3> f3{};
                for (int d = 0; d < dim; ++d)
                    f3[static_cast<std::size_t>(d)] = force[d];
                gpu_->set_body_force(f3);
            }
        }
        const std::array<core::real_t, dim> &body_force() const
        {
            return blocks_.front()->kernel->body_force();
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
        // 设备后端只替换两个融合段内部（gather 末尾再跟 cut-link 壁面内核和
        // 非周期面补丁）：schedule、boundary 阶段和观测链都不变。限制（单块、
        // BGK/CentralMoment）在这里一次拒绝，避免内核里出现半支持的路径。

        /// Attach the device moment kernels to this engine.  Returns false and
        /// fills `error` when the geometry or the physics is outside the device
        /// subset, or when the build has no CUDA backend.
        bool enable_gpu(std::string &error)
        {
            static_assert(std::is_same_v<MacroT, core::real_t> &&
                              std::is_same_v<PiT, core::real_t>,
                          "the device moment kernel stores compute precision; "
                          "decode quantized storage first");

            error.clear();
            if (gpu_)
            {
                error = "the device moment engine is already attached";
                return false;
            }
            if (blocks_.size() != 1)
            {
                error =
                    "the device moment kernel runs one block; a decomposed "
                    "input needs the halo strategy first";
                return false;
            }

            auto &block = *blocks_.front();

            // 松弛规则：S1 只有 BGK 与 CentralMoment；Cumulant 需要完整的
            // 变换链，留给后续阶段。
            const std::string collision_name = kernel().collision_name();
            backend::MomentGpuCollision kind;
            if (collision_name == "BGK")
                kind = backend::MomentGpuCollision::Bgk;
            else if (collision_name == "CentralMoment")
                kind = backend::MomentGpuCollision::CentralMoment;
            else
            {
                error = "the device moment kernel does not implement the '" +
                        collision_name +
                        "' collision yet; use BGK or CentralMoment";
                return false;
            }

            auto &storage = *block.storage;
            if (storage.current().macro.padded_nodes() !=
                    storage.current().pi.padded_nodes() ||
                storage.current().macro.num_nodes() !=
                    storage.current().pi.num_nodes())
            {
                error =
                    "the moment layers have inconsistent strides; the device "
                    "copy needs one stride for every component";
                return false;
            }

            backend::MomentGpuConfig config;
            config.nx = block.grid.nx;
            config.ny = block.grid.ny;
            config.nz = block.grid.nz;
            config.periodic = block.grid.periodic;
            config.dimension = dim;
            config.q = Lattice::Q;
            config.n_macro = storage_t::layout::n_macro;
            config.n_pi = storage_t::layout::n_pi;
            config.num_nodes = storage.num_nodes();
            config.stride = storage.current().macro.padded_nodes();
            config.reconstruction_order = kernel().reconstruction_order();
            config.collision = kind;
            config.omega = omega_;
            for (int d = 0; d < dim; ++d)
                config.body_force[static_cast<std::size_t>(d)] =
                    kernel().body_force()[static_cast<std::size_t>(d)];

            // 几何：固体位图与 cut link 表由引擎建时整块拷到设备。壁面力的
            // 归约结果每步写回这里，再摊进 block 的累加器。
            config.solid = block.solid.empty() ? nullptr : block.solid.data();
            config.links = block.links.empty() ? nullptr : block.links.data();
            config.num_links = block.links.size();
            gpu_force_zones_ = static_cast<int>(block.wall_force.num_zones());
            gpu_force_records_.assign(
                static_cast<std::size_t>(1 + gpu_force_zones_) *
                    boundaries::moment::WallForceSink<dim>::record_size(),
                core::real_t(0));
            config.wall_force = gpu_force_records_.data();
            config.force_zones = gpu_force_zones_;

            backend::MomentGpuHostLayers layers;
            for (int layer = 0; layer < 2; ++layer)
            {
                layers.macro[layer] = storage.state(layer).macro.data();
                layers.pi[layer] = storage.state(layer).pi.data();
            }

            gpu_ = backend::make_moment_gpu_engine(config, layers, error);
            if (!gpu_)
                return false;

            backend_ = BackendKind::Cuda;
            gpu_host_dirty_ = true; // 宿主状态此刻是权威
            return true;
        }

        bool uses_gpu() const { return static_cast<bool>(gpu_); }

        bool gpu_diverged() const { return gpu_ && gpu_->diverged(); }

        const char *gpu_name() const { return gpu_ ? gpu_->name() : ""; }

        /// 追加一批非周期面补丁（MomentScheme::add_boundary 逐 zone 调用）。
        /// 补丁只是节点列表，注册完之后不再变化；置脏标记让下一段 stream 下发
        /// 一次。CPU 路径上这些条目没有任何作用。
        void add_gpu_patches(
            const std::vector<backend::MomentGpuPatch> &patches)
        {
            if (patches.empty())
                return;
            gpu_patches_.insert(gpu_patches_.end(), patches.begin(),
                                patches.end());
            gpu_patches_dirty_ = true;
        }

        /// Device-to-host hook.  IO readers operate on host memory, so a GPU
        /// backend installs a copy here and calls sync_to_host() before a
        /// writer touches the state.  Empty means the state is already host
        /// resident.
        using host_sync_fn = std::function<void()>;
        void set_host_sync(host_sync_fn fn) { host_sync_ = std::move(fn); }
        bool has_host_sync() const
        {
            return static_cast<bool>(host_sync_) || static_cast<bool>(gpu_);
        }
        /// Pull the authoritative layer to the host.  A device run only copies
        /// when the device actually owns the state; between initialization and
        /// the first collide the host is still the source.
        void sync_to_host()
        {
            if (gpu_)
            {
                if (!gpu_host_dirty_)
                    gpu_->download_current();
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
            if (gpu_)
                sync_to_host();
            return blocks_.front()->state_view();
        }

        /// Overwrite both layers of every block.  `init` receives the global
        /// coordinate; padded ghost nodes outside a periodic wrap are filled
        /// with `ghost_rho`, zero velocity and zero Pi.
        template <class Init>
        void initialize(Init init, core::real_t ghost_rho = core::real_t(1))
        {
            for (auto &block : blocks_)
            {
                auto apply = [&](view_t view) {
                    for (core::Index n = 0; n < block->bd.total_nodes(); ++n)
                    {
                        int gx = 0, gy = 0, gz = 0;
                        if (!block->bd.local_to_global_wrapped(
                                n, grid_spec_, gx, gy, gz))
                        {
                            view.set_rho(n, ghost_rho);
                            for (int d = 0; d < dim; ++d)
                                view.set_u(n, d, core::real_t(0));
                            for (int c = 0; c < opencal::representation::moment::MomentLayout<dim>::n_pi; ++c)
                                view.set_pi(n, c, core::real_t(0));
                            continue;
                        }
                        init(gx, gy, gz, view, n);
                    }
                };
                apply(block->current_view());
                apply(block->next_view());
            }
            // 宿主刚被整体重写，下一次 collide 之前必须重新上传。
            if (gpu_)
                gpu_host_dirty_ = true;
        }

        /// Visit every inner (non-halo) node with its global coordinate and
        /// local memory index.  Solid nodes are included; a caller can skip
        /// them by consulting its own mask.
        template <class Fn>
        void for_each_inner(Fn fn)
        {
            for (auto &block : blocks_)
            {
                auto view = block->current_view();
                const auto &bd = block->bd;
                for (core::Index iz = bd.inner_z_begin();
                     iz < bd.inner_z_end(); ++iz)
                    for (core::Index iy = bd.inner_y_begin();
                         iy < bd.inner_y_end(); ++iy)
                        for (core::Index ix = bd.inner_x_begin();
                             ix < bd.inner_x_end(); ++ix)
                        {
                            int gx = 0, gy = 0, gz = 0;
                            bd.local_to_global(
                                static_cast<int>(ix) - bd.halo_x(),
                                static_cast<int>(iy) - bd.halo_y(),
                                static_cast<int>(iz) - bd.halo_z(),
                                gx, gy, gz);
                            fn(gx, gy, gz, view,
                               bd.coord_to_index(static_cast<int>(ix),
                                                 static_cast<int>(iy),
                                                 static_cast<int>(iz)));
                        }
            }
        }

    private:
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
            // 设备路径：归约结果已经在 download_next() 里取回，这里只把它摊回
            // block 的累加器；下面逐 block 的搬运与原点平移保持不变。
            if (gpu_ && !gpu_force_records_.empty())
                blocks_.front()->wall_force.assign_flat(
                    gpu_force_records_.data(),
                    static_cast<std::size_t>(1 + gpu_force_zones_));

            for (auto &block : blocks_)
            {
                const std::size_t zones = block->wall_force.num_zones();
                if (force_.num_zones() < zones)
                    force_.resize_zones(zones);

                // The kernel accumulates about the block origin; shift to the
                // global origin with r x F.
                const int rx = static_cast<int>(block->bd.off_x()) -
                               block->bd.halo_x();
                const int ry = static_cast<int>(block->bd.off_y()) -
                               block->bd.halo_y();
                const int rz = static_cast<int>(block->bd.off_z()) -
                               block->bd.halo_z();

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

        GridSpec grid_spec_;
        std::vector<std::unique_ptr<block_t>> blocks_;
        std::unique_ptr<halo_t> halo_;
        /// 设备后端：两个融合段在内部换成 collide / gather_tile，gather 末尾
        /// 再跟 cut-link 壁面内核。为空表示纯 CPU，原有路径逐字不变。
        std::unique_ptr<backend::MomentGpuEngine> gpu_;
        /// 宿主层比设备层新（初始化、复位外力），下一次 collide 前要上传。
        bool gpu_host_dirty_ = false;
        /// 设备侧壁面力的落点：记录 0 是总计，记录 1 + z 是 zone z。
        std::vector<core::real_t> gpu_force_records_;
        int gpu_force_zones_ = 0;
        /// 每步传给设备引擎的移动壁速度镜像（zone 顺序、3 分量定长）。
        std::vector<std::array<core::real_t, 3>> gpu_zone_velocity_;
        /// 非周期面补丁的设备镜像；注册边界时累加，置脏后由下一段 stream 下发。
        std::vector<backend::MomentGpuPatch> gpu_patches_;
        bool gpu_patches_dirty_ = false;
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
        /// 该 sweep 的语义已经在设备内核里实现（目前是入口/出口三种面条件）。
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

    void add_boundary(const std::string &name,
                      const boundaries::moment::BoundarySpec &spec)
    {
        add_boundary(0, boundaries::moment::parse_kind(name), spec);
    }

    /// Build one boundary instance and register the two sweeps that share it:
    /// pre-stream in PreCollision, post-stream in Boundary.
    void add_boundary(int block_index, BoundaryKind kind,
                      const boundaries::moment::BoundarySpec &spec)
    {
        auto &block = engine_->block(block_index);
        auto condition = block.add_boundary(kind, spec);

        // 入口与两种出口只写下一层的补丁节点，设备内核用同一份 patch 表实现；
        // 另外三种（对称、周期等）仍只有宿主 sweep。
        const bool device_handled =
            kind == BoundaryKind::VelocityInlet ||
            kind == BoundaryKind::ZeroGradientOutlet ||
            kind == BoundaryKind::ConvectiveOutlet;
        if (device_handled)
            append_gpu_patches(kind, spec);

        const std::string label = boundaries::moment::to_string(kind);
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
    void append_gpu_patches(BoundaryKind kind,
                            const boundaries::moment::BoundarySpec &spec)
    {
        backend::MomentGpuPatch base;
        base.kind = (kind == BoundaryKind::VelocityInlet)
                        ? backend::MomentGpuPatch::VelocityInlet
                        : (kind == BoundaryKind::ZeroGradientOutlet
                               ? backend::MomentGpuPatch::ZeroGradientOutlet
                               : backend::MomentGpuPatch::ConvectiveOutlet);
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
        engine_->add_gpu_patches(entries);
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
        return engine_->storage().current_index();
    }

    void set_clock(core::Index step, int parity) override {
        engine_->set_step(static_cast<std::uint64_t>(step));
        engine_->storage().set_current_index(parity);
    }

    void state_restored() override { engine_->mark_host_dirty(); }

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
            // the cut-link wall pass.  Moment boundaries only write their own
            // block's next layer today; a future boundary that reads a
            // neighbour's next layer must re-check the multi-block order.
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
            const auto nxt =
                engine_->block(static_cast<int>(b)).next_view();
            for (core::Index i = 0; i < nxt.num_nodes(); ++i) {
                if (!std::isfinite(nxt.rho(i))) {
                    return false;
                }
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
