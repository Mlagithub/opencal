#pragma once
// ============================================================================
//  moment_observation_services.hpp — moment capability adapter
// ============================================================================
//
//  The engine is owned by MomentScheme; this adapter only borrows it.  It is
//  created by the moment builder and stored in SimulationAssembly, which is
//  destroyed before the scheme, so the borrowed pointer stays valid.

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/rules/force_rule.hpp>
#include <OpenCAL/io/state_codec_moment.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/observers/sampling.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace opencal::pipeline::moment
{

    /// 宏观快照的生命周期标记：数据是否完整、属于哪一步、重建过几次。
    ///
    /// 与存储分开，是因为「重建中途失败」的行为需要能单独验证：开始重建时先
    /// 撤销标记，只有整份数据写完才重新登记步号。异常穿出重建过程时，旧步的
    /// 读取会落空，重建计数也不增加。
    class StepTaggedSnapshot
    {
      public:
        /// 开始重建：数据写完之前，缓冲区不代表任何一步。
        void begin_rebuild()
        {
            ready_ = false;
        }

        /// 重建成功：登记数据所属的步，并计入一次重建。
        void complete(core::Index step, int parity)
        {
            step_ = step;
            parity_ = parity;
            ready_ = true;
            ++rebuilds_;
        }

        /// 已完整物化，且标记与期望的步一致。
        bool matches(core::Index step, int parity) const
        {
            return ready_ && step == step_ && parity == parity_;
        }

        std::size_t rebuilds() const
        {
            return rebuilds_;
        }

      private:
        core::Index step_ = 0;
        int parity_ = 0;
        bool ready_ = false;
        std::size_t rebuilds_ = 0;
    };

    template <class Lattice, class SgsModel = opencal::dynamics::relaxation::NoSgs>
    class MomentObservationServices final : public observers::IObservationServices,
                                            public observers::IMomentServices
    {
      public:
        using Engine = scheme::HOMEEngine<Lattice, core::real_t, core::real_t, SgsModel>;

        MomentObservationServices(Engine &engine, core::Index nodes, int dim, core::Index nx,
                                  core::Index ny, core::Index nz)
            : engine_(engine), global_grid_(engine.grid_spec()), nodes_(nodes), dim_(dim),
              nx_(global_grid_.dims().x), ny_(global_grid_.dims().y), nz_(global_grid_.dims().z)
        {
            ASSERT_ENSURE(nx_ == nx && ny_ == ny && nz_ == nz, ConfigValidationFailed,
                          "MomentObservationServices",
                          "engine global grid dimensions disagree with the reported extents");
            const int n_blocks = static_cast<int>(engine_.num_local_blocks());
            snapshots_.reserve(static_cast<std::size_t>(n_blocks));
            block_geometries_.reserve(static_cast<std::size_t>(n_blocks));
            for (int local_block_index = 0; local_block_index < n_blocks; ++local_block_index)
            {
                const auto &block_domain = engine_.block(local_block_index).block_domain;
                snapshots_.push_back(
                    std::make_unique<MacroSnapshot>(block_domain.total_nodes(), block_domain.nx(),
                                                    block_domain.ny(), block_domain.nz()));
                // 块几何只依赖引擎内稳定存放的块域与全局网格，构造期一次建好，
                // 观测与能谱 staging 复用同一份换算，不再逐次重建。
                block_geometries_.push_back(
                    std::make_unique<domain::BlockGeometry>(block_domain, global_grid_));
            }
        }

        const observers::IMomentServices *moment() const override
        {
            return this;
        }

        /// Engine whose state this adapter exposes.  The coarse builder uses it
        /// to read the fine level's committed update nodes for residual sampling.
        const Engine &engine() const
        {
            return engine_;
        }

        /// Common macro capability: both representations expose rho/u, so the
        /// moment adapter can answer the same queries the PDF one does.
        ///
        /// 每个本地块独立持有快照缓冲区，按（块, 分布）回答；地址越界返回空
        /// 而不是退回第 0 块。同一 (step, parity) 内首次访问重建整轮全部块，
        /// 因此一个 interval 上多个 observer 触发的设备同步与宏观重算都只发生
        /// 一次。返回的缓冲区自带步标记，`macro_at()` 只回答与标记一致的步。
        std::optional<domain::MacroFieldView> macro(observers::MacroRef where = {}) const override
        {
            if (where.distribution != 0 || where.block >= snapshots_.size())
                return std::nullopt;

            // 快照归属于一个已提交的引擎状态：步号与层号（parity）共同标识它。
            // 走完一步后两者都会变，缓存自然失效，不会把上一步的数据当成当前值。
            const core::Index step = static_cast<core::Index>(engine_.step_index());
            const int parity = engine_.current_parity();
            if (!all_tagged(step, parity))
                rebuild_all(step, parity);
            return snapshots_[where.block]->at(step, parity);
        }

        /// 表示字段视图导出：由 moment codec 从同一份宏观快照物化，供场快照
        /// 输出与 checkpoint 共用字段枚举。
        std::optional<domain::AnyFieldView> field_snapshot(
            observers::MacroRef where = {}) const override
        {
            if (where.distribution != 0 || where.block >= snapshots_.size())
                return std::nullopt;
            const core::Index step = static_cast<core::Index>(engine_.step_index());
            const int parity = engine_.current_parity();
            if (!all_tagged(step, parity))
                rebuild_all(step, parity);
            return snapshots_[where.block]->field_snapshot();
        }

        /// 按块读取已经物化的快照；缓冲区属于别的步（或尚未物化）时返回空，
        /// 不触发重建。观察器不需要它，它存在是为了让「缓冲区只对当前步有效」
        /// 成为可验证的约束，而不是只写在注释里。
        std::optional<domain::MacroFieldView> macro_at(std::size_t block, core::Index step,
                                                       int parity) const
        {
            if (block >= snapshots_.size())
                return std::nullopt;
            return snapshots_[block]->at(step, parity);
        }

        /// 单块调用的便捷入口：块号 0。多块调用方必须给出块号，否则无法区分
        /// 同一 rank 上不同块的快照。
        std::optional<domain::MacroFieldView> macro_at(core::Index step, int parity) const
        {
            return macro_at(0, step, parity);
        }

        /// 本步宏观快照的整轮重建（含设备同步）次数；命中缓存时不增加。
        /// 整轮重建统一登记所有本地块，因此每个 (step, parity) 首次物化只计一次，
        /// 与本地块数无关。
        std::size_t macro_rebuilds() const
        {
            return round_rebuilds_;
        }

        /// 单块被登记为可用的次数：与整轮计数同增，按块查询可验证每块都真正
        /// 写入了本轮数据，而不是只登记了第 0 块。
        std::size_t macro_rebuilds(std::size_t block) const
        {
            return block < snapshots_.size() ? snapshots_[block]->rebuilds() : 0;
        }

        /// 本步触发 sync_to_host 的次数；同一 (step, parity) 内只加一。
        std::size_t host_syncs() const
        {
            return host_syncs_;
        }

        /// 恢复快照可能落在与缓存相同的 (step, parity) 上：内容已被替换而键没变，
        /// 必须撤销已物化的宏观快照与同步标记，让下一次读取重新同步并重建。
        void state_restored() override
        {
            for (auto &snapshot : snapshots_)
                snapshot->invalidate();
            host_synced_ = false;
        }

        /// 保证当前 (step, parity) 的权威层已发布到主机。宏观快照、动能与
        /// 能谱 staging 共用这一入口，同一步内至多同步一次。
        void ensure_host_synced() const
        {
            const core::Index step = static_cast<core::Index>(engine_.step_index());
            const int parity = engine_.current_parity();
            if (host_synced_ && step == host_sync_step_ && parity == host_sync_parity_)
                return;

            engine_.sync_to_host();
            host_sync_step_ = step;
            host_sync_parity_ = parity;
            host_synced_ = true;
            ++host_syncs_;
        }

        double kinetic_energy() const override
        {
            // 与观察器共用同一份宏观快照：速度必须含半力修正，且同一步内
            // 不再重复同步或重建。口径为各块内区全部格点：各块自有区恰好划分
            // 全局网格一次，halo 不在内区因此不会被重复计数；固壁格点速度为
            // 零、贡献为零，物理边界面格点仍属于全局网格，必须计入才能保持
            // 单块与任意分解方式下的动能一致。
            const core::Index step = static_cast<core::Index>(engine_.step_index());
            // 快照缺失或重建失败只记在本地标志里，与能量在同一数组里归约：
            // 提前返回会跳过集合通信；只有失败 rank 报错会让其余 rank 用少一块
            // 的结果继续推进。标志求和让所有 rank 得到同一结论并一致失败。
            bool complete = !snapshots_.empty();
            std::string failure;
            int parity = 0;
            if (complete)
            {
                try
                {
                    parity = engine_.current_parity();
                    if (!all_tagged(step, parity))
                        rebuild_all(step, parity);
                }
                catch (const std::exception &error)
                {
                    complete = false;
                    failure = error.what();
                }
            }

            double ek = 0.0;
            const int n_blocks = static_cast<int>(snapshots_.size());
            for (int local_block_index = 0; local_block_index < n_blocks; ++local_block_index)
            {
                const auto snapshot =
                    snapshots_[static_cast<std::size_t>(local_block_index)]->at(step, parity);
                if (!snapshot)
                {
                    complete = false;
                    continue;
                }
                const auto &block_domain = engine_.block(local_block_index).block_domain;
                const domain::BlockGeometry &geometry =
                    *block_geometries_[static_cast<std::size_t>(local_block_index)];
                for (core::Index lz = block_domain.inner_z_begin(); lz < block_domain.inner_z_end();
                     ++lz)
                    for (core::Index ly = block_domain.inner_y_begin();
                         ly < block_domain.inner_y_end(); ++ly)
                        for (core::Index lx = block_domain.inner_x_begin();
                             lx < block_domain.inner_x_end(); ++lx)
                        {
                            const core::Index i = geometry.to_memory_index(core::LatticeIndex{
                                static_cast<int>(lx), static_cast<int>(ly), static_cast<int>(lz)});
                            double u2 = 0.0;
                            for (int d = 0; d < dim_; ++d)
                            {
                                const double u = static_cast<double>(snapshot->u(i, d));
                                u2 += u * u;
                            }
                            ek += 0.5 * static_cast<double>(snapshot->rho(i)) * u2;
                        }
            }
            std::array<core::real_t, 2> sums{static_cast<core::real_t>(ek),
                                             complete ? core::real_t(0) : core::real_t(1)};
            communication::global_sum_array(core::span<core::real_t>(sums.data(), sums.size()));
            if (sums[1] != core::real_t(0))
                throw std::runtime_error(
                    failure.empty() ? "MomentObservationServices: kinetic energy needs a "
                                      "macro snapshot for every local block at the current "
                                      "step"
                                    : failure);
            return static_cast<double>(sums[0]);
        }

        void stage_spectrum(observers::MomentSpectrumStage &stage) const override
        {
            // 速度取自宏观快照而不是引擎当前视图：快照已含半力修正，并与
            // 动能共用同一次设备同步与重建；节点交错布局保持不变。节点口径
            // 与动能一致：取各块内区全部格点，内区恰好划分全局网格一次，halo
            // 不在内区因此不会重复累加；固壁格点速度为零，物理边界面仍属于
            // 全局网格，所以单块与任意分解方式下的全局速度表一致。
            stage.nx = nx_;
            stage.ny = ny_;
            stage.nz = nz_;
            stage.dim = dim_;
            const std::size_t n_velocity =
                static_cast<std::size_t>(nodes_) * static_cast<std::size_t>(dim_);

            const core::Index step = static_cast<core::Index>(engine_.step_index());
            int parity = 0;
            bool complete = !snapshots_.empty();
            std::string failure;
            if (complete)
            {
                try
                {
                    parity = engine_.current_parity();
                    if (!all_tagged(step, parity))
                        rebuild_all(step, parity);
                }
                catch (const std::exception &error)
                {
                    complete = false;
                    failure = error.what();
                }
            }

            const bool single_global_block = [&]()
            {
                if (snapshots_.size() != 1)
                    return false;
                const auto &first_block = engine_.block(0).block_domain;
                return first_block.halo_x() == 0 && first_block.halo_y() == 0 &&
                       first_block.halo_z() == 0 && first_block.total_nodes() == nodes_ &&
                       first_block.nx() == nx_ && first_block.ny() == ny_ &&
                       first_block.nz() == nz_;
            }();

            const auto &mpi = communication::MpiGuard::instance();
            const bool distributed = mpi.enabled() && mpi.size() > 1;
            if (!distributed)
            {
                stage.velocity.assign(n_velocity, core::real_t(0));
                if (single_global_block)
                {
                    const auto snapshot = snapshots_[0]->at(step, parity);
                    if (snapshot)
                        for (core::Index i = 0; i < nodes_; ++i)
                            for (int d = 0; d < dim_; ++d)
                                stage.velocity[static_cast<std::size_t>(i) *
                                                   static_cast<std::size_t>(dim_) +
                                               static_cast<std::size_t>(d)] = snapshot->u(i, d);
                    else
                        complete = false;
                }
                else
                {
                    const int n_blocks = static_cast<int>(snapshots_.size());
                    for (int local_block_index = 0; local_block_index < n_blocks;
                         ++local_block_index)
                    {
                        const auto block_snapshot =
                            snapshots_[static_cast<std::size_t>(local_block_index)]->at(step,
                                                                                        parity);
                        if (!block_snapshot)
                        {
                            complete = false;
                            continue;
                        }
                        const auto &block_domain = engine_.block(local_block_index).block_domain;
                        const domain::BlockGeometry &geometry =
                            *block_geometries_[static_cast<std::size_t>(local_block_index)];
                        for (core::Index lz = block_domain.inner_z_begin();
                             lz < block_domain.inner_z_end(); ++lz)
                            for (core::Index ly = block_domain.inner_y_begin();
                                 ly < block_domain.inner_y_end(); ++ly)
                                for (core::Index lx = block_domain.inner_x_begin();
                                     lx < block_domain.inner_x_end(); ++lx)
                                {
                                    const core::LatticeIndex memory_cell{static_cast<int>(lx),
                                                                         static_cast<int>(ly),
                                                                         static_cast<int>(lz)};
                                    const core::LatticeIndex global_cell =
                                        geometry.to_global(memory_cell);
                                    if (!global_grid_.box().contains(global_cell))
                                        continue;
                                    const core::Index local_i =
                                        geometry.to_memory_index(memory_cell);
                                    const core::Index global_i =
                                        global_grid_.flat_index(global_cell);
                                    for (int d = 0; d < dim_; ++d)
                                        stage.velocity[static_cast<std::size_t>(global_i) *
                                                           static_cast<std::size_t>(dim_) +
                                                       static_cast<std::size_t>(d)] =
                                            block_snapshot->u(local_i, d);
                                }
                    }
                }
                if (!complete)
                    throw std::runtime_error(
                        failure.empty()
                            ? "MomentObservationServices: energy spectrum staging needs a "
                              "macro snapshot for every local block at the current step"
                            : failure);
                return;
            }

            // 分布式路径先做一次标量状态归约，保证所有 rank 对缺快照和分支
            // 选择看到同一结论；之后只把各 rank 自有内区打包送往 rank 0，
            // 非 0 rank 不分配全局速度表，避免全量 allgather 在每个 rank 上
            // 重复驻留整张网格。
            std::array<core::real_t, 2> status{complete ? core::real_t(0) : core::real_t(1),
                                               single_global_block ? core::real_t(1)
                                                                   : core::real_t(0)};
            communication::global_sum_array(core::span<core::real_t>(status.data(), status.size()));
            if (status[0] != core::real_t(0))
                throw std::runtime_error(
                    failure.empty() ? "MomentObservationServices: energy spectrum staging needs a "
                                      "macro snapshot for every local block at the current step"
                                    : failure);
            const core::real_t ranks = static_cast<core::real_t>(mpi.size());
            if (status[1] != core::real_t(0) && status[1] != ranks)
                throw std::runtime_error(
                    "MomentObservationServices: ranks disagree on whether the global "
                    "grid is a single block; the spectrum staging paths cannot be mixed");

            const bool is_root = mpi.rank() == 0;
            stage.velocity.clear();
            stage.has_shell_energy = false;
            stage.shell_energy.clear();
            const int n_blocks = static_cast<int>(snapshots_.size());
            for (int local_block_index = 0; local_block_index < n_blocks; ++local_block_index)
            {
                const auto block_snapshot =
                    snapshots_[static_cast<std::size_t>(local_block_index)]->at(step, parity);
                if (!block_snapshot)
                {
                    // 快照在状态归约之后消失属于实现错误；各 rank 已约定完整，
                    // 这里在任何 gather 之前抛出，避免把不完整速度表交给能谱计算。
                    throw std::runtime_error(
                        failure.empty()
                            ? "MomentObservationServices: energy spectrum staging lost a "
                              "macro snapshot while packing"
                            : failure);
                }
            }

            // 分块、按分量归约：rank 0 只保留单个分量的复数 FFT 场与一个
            // 分块接收缓冲，不再物化整张全局速度表，也不在一次 gatherv
            // 中同时持有全部 rank 载荷与接收缓冲。
            constexpr core::Index kChunkCells = 32768;
            const core::Index chunk_cells = std::max<core::Index>(1, std::min(nodes_, kChunkCells));
            const core::Index chunk_count = (nodes_ + chunk_cells - 1) / chunk_cells;
            const int kmax = observers::moment::spectrum_shell_max(nx_, ny_, nz_);
            std::vector<double> shell(static_cast<std::size_t>(kmax) + 2, 0.0);
            const std::size_t reserve_bytes = static_cast<std::size_t>(chunk_cells) *
                                                  (sizeof(std::uint64_t) + sizeof(core::real_t)) +
                                              16;

            for (int component = 0; component < dim_; ++component)
            {
                std::vector<std::complex<double>> field;
                if (is_root)
                    field.assign(static_cast<std::size_t>(nodes_), std::complex<double>(0.0, 0.0));

                for (core::Index chunk = 0; chunk < chunk_count; ++chunk)
                {
                    const core::Index chunk_begin = chunk * chunk_cells;
                    const core::Index chunk_end = std::min(nodes_, chunk_begin + chunk_cells);
                    std::vector<char> local_bytes;
                    local_bytes.reserve(reserve_bytes);
                    const auto append_u64 = [&local_bytes](std::uint64_t value)
                    {
                        const char *bytes = reinterpret_cast<const char *>(&value);
                        local_bytes.insert(local_bytes.end(), bytes, bytes + sizeof(value));
                    };
                    const auto append_real = [&local_bytes](core::real_t value)
                    {
                        const char *bytes = reinterpret_cast<const char *>(&value);
                        local_bytes.insert(local_bytes.end(), bytes, bytes + sizeof(value));
                    };
                    append_u64(0); // segment size, patched after the entries are encoded
                    append_u64(0); // entry count, patched after the entries are encoded
                    std::uint64_t entry_count = 0;
                    for (int local_block_index = 0; local_block_index < n_blocks;
                         ++local_block_index)
                    {
                        const auto block_snapshot =
                            snapshots_[static_cast<std::size_t>(local_block_index)]->at(step,
                                                                                        parity);
                        const auto &block_domain = engine_.block(local_block_index).block_domain;
                        const domain::BlockGeometry &geometry =
                            *block_geometries_[static_cast<std::size_t>(local_block_index)];
                        for (core::Index lz = block_domain.inner_z_begin();
                             lz < block_domain.inner_z_end(); ++lz)
                            for (core::Index ly = block_domain.inner_y_begin();
                                 ly < block_domain.inner_y_end(); ++ly)
                                for (core::Index lx = block_domain.inner_x_begin();
                                     lx < block_domain.inner_x_end(); ++lx)
                                {
                                    const core::LatticeIndex memory_cell{static_cast<int>(lx),
                                                                         static_cast<int>(ly),
                                                                         static_cast<int>(lz)};
                                    const core::LatticeIndex global_cell =
                                        geometry.to_global(memory_cell);
                                    if (!global_grid_.box().contains(global_cell))
                                        continue;
                                    const core::Index global_i =
                                        global_grid_.flat_index(global_cell);
                                    if (global_i < chunk_begin || global_i >= chunk_end)
                                        continue;
                                    const core::Index local_i =
                                        geometry.to_memory_index(memory_cell);
                                    append_u64(static_cast<std::uint64_t>(global_i));
                                    append_real(block_snapshot->u(local_i, component));
                                    ++entry_count;
                                }
                    }
                    const std::uint64_t segment_size =
                        static_cast<std::uint64_t>(local_bytes.size()) - sizeof(std::uint64_t);
                    std::memcpy(local_bytes.data(), &segment_size, sizeof(segment_size));
                    std::memcpy(local_bytes.data() + sizeof(std::uint64_t), &entry_count,
                                sizeof(entry_count));

                    auto gathered =
                        communication::global_gather_bytes_to_root(std::move(local_bytes));
                    if (!is_root)
                        continue;

                    std::size_t offset = 0;
                    while (offset < gathered.size())
                    {
                        if (offset + sizeof(std::uint64_t) > gathered.size())
                            throw std::runtime_error(
                                "MomentObservationServices: malformed spectrum gather payload");
                        std::uint64_t packed_size = 0;
                        std::memcpy(&packed_size, gathered.data() + offset, sizeof(packed_size));
                        offset += sizeof(packed_size);
                        if (offset + packed_size > gathered.size())
                            throw std::runtime_error(
                                "MomentObservationServices: truncated spectrum gather payload");
                        const std::size_t end = offset + static_cast<std::size_t>(packed_size);
                        if (offset + sizeof(std::uint64_t) > end)
                            throw std::runtime_error(
                                "MomentObservationServices: missing spectrum entry count");
                        std::uint64_t packed_count = 0;
                        std::memcpy(&packed_count, gathered.data() + offset, sizeof(packed_count));
                        offset += sizeof(packed_count);
                        for (std::uint64_t entry = 0; entry < packed_count; ++entry)
                        {
                            if (offset + sizeof(std::uint64_t) > end)
                                throw std::runtime_error(
                                    "MomentObservationServices: truncated spectrum entry index");
                            std::uint64_t flat_cell = 0;
                            std::memcpy(&flat_cell, gathered.data() + offset, sizeof(flat_cell));
                            offset += sizeof(flat_cell);
                            if (flat_cell >= static_cast<std::uint64_t>(nodes_))
                                throw std::runtime_error(
                                    "MomentObservationServices: spectrum entry index outside the "
                                    "global grid");
                            if (offset + sizeof(core::real_t) > end)
                                throw std::runtime_error(
                                    "MomentObservationServices: truncated spectrum entry value");
                            core::real_t value = 0;
                            std::memcpy(&value, gathered.data() + offset, sizeof(value));
                            offset += sizeof(value);
                            field[static_cast<std::size_t>(flat_cell)] +=
                                std::complex<double>(static_cast<double>(value), 0.0);
                        }
                        if (offset != end)
                            throw std::runtime_error(
                                "MomentObservationServices: spectrum gather segment length "
                                "mismatch");
                    }
                }
                if (!is_root)
                    continue;
                observers::moment::detail::fft3(field, nx_, ny_, nz_);
                observers::moment::accumulate_spectrum_shell(field, nx_, ny_, nz_, shell);
            }
            if (!is_root)
                return;
            stage.has_shell_energy = true;
            stage.shell_max = kmax;
            stage.shell_energy = std::move(shell);
        }

        // 力累加器在每步边界提交时已把全部本地块累加到同一组总量，并经 MPI
        // 打包归约成所有 rank 一致的值；zone 数量在装配阶段已校验各 rank 相同，
        // 因此这里直接读取就是多块、多 rank 的全局结果，不再二次归约。
        std::array<core::real_t, 3> wall_force() const override
        {
            std::array<core::real_t, 3> out{0, 0, 0};
            const auto &total = engine_.force().total();
            for (int d = 0; d < Engine::dim; ++d)
                out[static_cast<std::size_t>(d)] = total[static_cast<std::size_t>(d)];
            return out;
        }

        std::array<core::real_t, 3> wall_force_pressure() const override
        {
            std::array<core::real_t, 3> out{0, 0, 0};
            const auto &total = engine_.force().pressure();
            for (int d = 0; d < Engine::dim; ++d)
                out[static_cast<std::size_t>(d)] = total[static_cast<std::size_t>(d)];
            return out;
        }

        std::array<core::real_t, 3> wall_force_viscous() const override
        {
            std::array<core::real_t, 3> out{0, 0, 0};
            const auto &total = engine_.force().viscous();
            for (int d = 0; d < Engine::dim; ++d)
                out[static_cast<std::size_t>(d)] = total[static_cast<std::size_t>(d)];
            return out;
        }

      private:
        using view_t = typename Engine::view_t;
        using state_t =
            opencal::representation::moment::MomentState<Engine::dim, core::real_t, core::real_t>;

        /// 跨步复用的宏观快照缓冲区，带步标记。
        ///
        /// 每步重建到同一份存储里，避免逐步分配；单缓冲足够的前提是「哪一步
        /// 的数据」由标记决定而不是由缓冲区内容决定：所有读取都必须给出期望的
        /// (step, parity)，与标记不符就返回空。重建开始先撤销标记、写完整份
        /// 数据才登记新步，因此中途失败或步推进后旧视图都不会被当成当前值
        /// 交出去；缓冲区本身何时被覆盖与读者看到的步号无关。
        ///
        /// 返回的视图借用这份缓冲，只对登记的那一步有效：调用方不得跨步持有，
        /// 需要跨步留存必须当场拷出数值。
        class MacroSnapshot
        {
          public:
            MacroSnapshot(core::Index nodes, core::Index nx, core::Index ny, core::Index nz)
                : nx_(nx), ny_(ny), nz_(nz), nodes_(nodes)
            {
            }

            /// 读取标记一致且已物化的快照；否则返回空。
            std::optional<domain::MacroFieldView> at(core::Index step, int parity) const
            {
                if (!tag_.matches(step, parity))
                    return std::nullopt;
                return domain::MacroFieldView(domain::AnyFieldView(*view_), nx_, ny_, nz_);
            }

            /// 准备写入：首次调用分配私有层。
            ///
            /// 重建完成前先撤销标记：中途异常时，缓冲区里是半份新数据，不能被
            /// 当成任何一步的完整快照读出去。
            view_t &prepare()
            {
                invalidate();
                if (!state_)
                    state_ = std::make_unique<state_t>(nodes_, 1);
                if (!view_)
                    view_ = std::make_unique<view_t>(*state_);
                return *view_;
            }

            /// 撤销旧步标记；整轮重建开始前对所有块先调用，任何一块写入抛
            /// 异常时其余块也不会残留上一轮的标记。
            void invalidate()
            {
                tag_.begin_rebuild();
            }

            /// 物化完成，登记这份数据所属的步。
            void mark(core::Index step, int parity)
            {
                tag_.complete(step, parity);
            }

            bool matches(core::Index step, int parity) const
            {
                return tag_.matches(step, parity);
            }

            core::Index num_nodes() const
            {
                return nodes_;
            }
            std::size_t rebuilds() const
            {
                return tag_.rebuilds();
            }

            std::optional<domain::AnyFieldView> field_snapshot() const
            {
                if (!view_)
                    return std::nullopt;
                io::MomentStateCodec<Engine::dim, core::real_t, core::real_t> codec(*view_);
                return codec.field_snapshot();
            }

          private:
            core::Index nx_ = 0, ny_ = 0, nz_ = 1;
            core::Index nodes_ = 0;
            std::unique_ptr<state_t> state_;
            std::unique_ptr<view_t> view_;
            StepTaggedSnapshot tag_;
        };

        bool all_tagged(core::Index step, int parity) const
        {
            if (snapshots_.empty())
                return false;
            for (const auto &snapshot : snapshots_)
            {
                if (!snapshot->matches(step, parity))
                    return false;
            }
            return true;
        }

        void rebuild_all(core::Index step, int parity) const
        {
            for (auto &snapshot : snapshots_)
                snapshot->invalidate();
            ensure_host_synced();

            // The stored velocity is the momentum velocity.  Observers see the
            // physical velocity, which adds the half-force correction; the
            // correction is a pure output transformation, so it is written into a
            // private layer and leaves the simulation state untouched.
            const auto &force = engine_.body_force();
            const int n_blocks = static_cast<int>(snapshots_.size());
            for (int local_block_index = 0; local_block_index < n_blocks; ++local_block_index)
            {
                auto &snapshot = *snapshots_[static_cast<std::size_t>(local_block_index)];
                auto &view = snapshot.prepare();
                auto cur = engine_.block(local_block_index).current_view();
                const auto &block_domain = engine_.block(local_block_index).block_domain;
                const domain::BlockGeometry &geometry =
                    *block_geometries_[static_cast<std::size_t>(local_block_index)];
                // halo 节点不会被本步的 gather 写回，仍保留交换前的状态，不是
                // 有效的当前步物理场；快照显式写零，使输出缓冲区对任意读者都有
                // 确定值。内区格点按当前状态填充，采样与场输出只消费内区（或
                // 按 target 节点列表）。
                for (core::Index lz = 0; lz < block_domain.nz(); ++lz)
                    for (core::Index ly = 0; ly < block_domain.ny(); ++ly)
                        for (core::Index lx = 0; lx < block_domain.nx(); ++lx)
                        {
                            const core::LatticeIndex memory_cell{
                                static_cast<int>(lx), static_cast<int>(ly), static_cast<int>(lz)};
                            const core::Index n = geometry.to_memory_index(memory_cell);
                            const bool inner = geometry.contains_inner_memory(memory_cell);
                            if (!inner)
                            {
                                view.set_rho(n, core::real_t(0));
                                for (int d = 0; d < dim_; ++d)
                                    view.set_u(n, d, core::real_t(0));
                                for (int c = 0; c < view_t::layout::n_pi; ++c)
                                    view.set_pi(n, c, core::real_t(0));
                                continue;
                            }
                            const core::real_t rho = cur.rho(n);
                            core::real_t u[Engine::dim];
                            core::real_t u_phys[Engine::dim];
                            core::real_t force_arr[Engine::dim];
                            for (int d = 0; d < dim_; ++d)
                            {
                                u[d] = cur.u(n, d);
                                force_arr[d] = force[static_cast<std::size_t>(d)];
                            }
                            dynamics::rules::macro_velocity<Lattice>(rho, u, force_arr, u_phys);
                            view.set_rho(n, rho);
                            for (int d = 0; d < dim_; ++d)
                                view.set_u(n, d, u_phys[d]);
                            for (int c = 0; c < view_t::layout::n_pi; ++c)
                                view.set_pi(n, c, cur.pi(n, c));
                        }
            }
            for (int local_block_index = 0; local_block_index < n_blocks; ++local_block_index)
                snapshots_[static_cast<std::size_t>(local_block_index)]->mark(step, parity);
            ++round_rebuilds_;
        }

        Engine &engine_;
        domain::GridGeometry global_grid_;
        core::Index nodes_;
        int dim_;
        core::Index nx_;
        core::Index ny_;
        core::Index nz_;
        mutable std::vector<std::unique_ptr<MacroSnapshot>> snapshots_;
        /// 每块一份持久块几何，生命周期与引擎块域一致；与 snapshots_ 同序。
        std::vector<std::unique_ptr<domain::BlockGeometry>> block_geometries_;
        mutable bool host_synced_ = false;
        mutable core::Index host_sync_step_ = 0;
        mutable int host_sync_parity_ = 0;
        mutable std::size_t host_syncs_ = 0;
        mutable std::size_t round_rebuilds_ = 0;
    };

} // namespace opencal::pipeline::moment
