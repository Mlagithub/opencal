#pragma once
// ============================================================================
//  block_sampling.hpp — per-block sampling for observers
// ============================================================================
//
//  An observer used to read "the" macro field of "the" block, which only made
//  sense while one rank owned exactly one block.  With several blocks per rank
//  the sample has to name its block, and configuration coordinates have to be
//  global: x=29 denotes the same cell only if every block agrees where its own
//  cells sit in the global grid.
//
//  Only a block's own cells are sampled.  Ghost layers hold the previous
//  exchange round, so reading them would report a value that the neighbouring
//  block already owns (and count the same cell twice).

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/observers/output_naming.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace opencal::observers
{

    /// 块几何的持久缓存：BlockDomain 与引用它的 BlockGeometry 必须共享生命期，
    /// 避免把局部 BlockDomain 的地址交给会逃逸的几何对象。
    struct BlockGeometryHandle
    {
        domain::BlockDomain domain;
        domain::BlockGeometry geometry;

        BlockGeometryHandle(domain::BlockDomain block_domain, const domain::GridGeometry &grid)
            : domain(std::move(block_domain)), geometry(domain, grid)
        {
        }

        BlockGeometryHandle(const BlockGeometryHandle &) = delete;
        BlockGeometryHandle &operator=(const BlockGeometryHandle &) = delete;
    };

    inline std::shared_ptr<const BlockGeometryHandle> make_block_geometry_handle(
        const SimulationAssembly::BlockState &block, const domain::GridGeometry &grid)
    {
        return std::make_shared<BlockGeometryHandle>(block.domain(), grid);
    }

    /// 本 rank 上一块要采样的范围：块视图加上块内的本地内存下标。
    ///
    /// 宏观场的取数入口在配置期绑定成闭包：PDF 绑定到服务的（块, 分布）地址，
    /// 单测绑定到自己的动态视图。采样器因此不再缓存视图，也不需要知道宏观场
    /// 来自常驻存储还是每步重建。
    struct SampleTarget
    {
        /// 本块状态：几何、标志场、材质都属于它。单测可为空。
        const SimulationAssembly::BlockState *block = nullptr;
        /// 本块在 sim.blocks 里的序号（本地序号，不是 MpiBlockInfo::block_id）。
        std::size_t block_index = 0;
        /// 块内分布序号。PDF 多分布时非 0；力矩恒 0。
        std::size_t distribution = 0;
        /// 整域几何。块目标绑定全局几何；无块目标（单测/整域视图）直接使用它。
        std::shared_ptr<const domain::GridGeometry> grid_geometry;
        /// 块目标的持久几何缓存；几何换算全部委托给它，不在查询时重建。
        std::shared_ptr<const BlockGeometryHandle> block_geometry;
        /// 本块参与采样/统计的本地内存下标；空表示「整个视图」，只留给没有块状态
        /// 的目标。收敛监控在编译期按流体节点回填，其余采样器展开成具体下标。
        std::vector<core::Index> nodes;
        /// 本块本步的宏观场入口。为空表示该目标不提供宏观场。
        std::function<std::optional<domain::MacroFieldView>()> macro;
        /// 本块本步的表示状态字段视图，供场快照导出复用表示 codec。
        std::function<std::optional<domain::AnyFieldView>()> field_snapshot;
        /// 该片的附加数组：副分布宏观场（前缀为分布名）与块上的标量场，只由
        /// 快照消费。为空表示该片没有附加字段。
        std::function<std::vector<std::pair<std::string, domain::AnyFieldView>>()> extras;
    };

    namespace detail
    {

        /// 全局几何唯一来源：装配体必须携带已校验的 global_domain。
        inline std::shared_ptr<const domain::GridGeometry> make_shared_grid_geometry(
            const SimulationAssembly &sim)
        {
            ASSERT_ENSURE(sim.global_domain.Nx > 0 && sim.global_domain.Ny > 0 &&
                              sim.global_domain.Nz > 0,
                          ConfigValidationFailed, "Observers.Sampling",
                          "assembly has no resolved global domain geometry");
            return std::make_shared<domain::GridGeometry>(sim.global_domain);
        }

    } // namespace detail

    /// 每块取一份宏观场入口。闭包捕获服务的指针：服务对象由装配体持有，寿命
    /// 长于全部观察器，绑定只发生在配置期。
    ///
    /// 没有块列表的表示（力矩）整张网格就是唯一块，唯一入口按 (0, 0) 回答。
    inline std::vector<SampleTarget> make_sample_targets(const SimulationAssembly &sim,
                                                         const IObservationServices &services)
    {
        std::vector<SampleTarget> targets;
        if (sim.blocks.empty())
        {
            SampleTarget target;
            target.grid_geometry = detail::make_shared_grid_geometry(sim);
            const IObservationServices *svc = &services;
            // 闭包由目标自己的（块, 分布）构造：字段与取数地址只有一个来源。
            target.macro =
                [svc, block_index = target.block_index, distribution = target.distribution]()
            { return svc->macro(MacroRef{block_index, distribution}); };
            target.field_snapshot =
                [svc, block_index = target.block_index, distribution = target.distribution]()
            { return svc->field_snapshot(MacroRef{block_index, distribution}); };
            targets.push_back(std::move(target));
            return targets;
        }

        const auto grid = detail::make_shared_grid_geometry(sim);
        targets.reserve(sim.blocks.size());
        for (std::size_t local_block_index = 0; local_block_index < sim.blocks.size();
             ++local_block_index)
        {
            const auto &blk = sim.blocks[local_block_index];
            SampleTarget target;
            target.block = &blk;
            target.block_index = local_block_index;
            target.grid_geometry = grid;
            const domain::BlockDomain domain = blk.domain();
            if (grid && domain.nx() > 0 && domain.ny() > 0)
                target.block_geometry = make_block_geometry_handle(blk, *grid);
            const IObservationServices *svc = &services;
            target.macro =
                [svc, block_index = target.block_index, distribution = target.distribution]()
            { return svc->macro(MacroRef{block_index, distribution}); };
            target.field_snapshot =
                [svc, block_index = target.block_index, distribution = target.distribution]()
            { return svc->field_snapshot(MacroRef{block_index, distribution}); };
            target.extras = [svc, local_block_index, block = &blk]()
            {
                // 数组顺序与逐分布遍历一致：每块的标量场紧跟在该分布的宏观场
                // 之后，主分布的宏观场由 PieceSpec 单独提供。
                std::vector<std::pair<std::string, domain::AnyFieldView>> fields;
                for (std::size_t d = 0; d < block->distributions.size(); ++d)
                {
                    const auto &dist = block->distributions[d];
                    if (d > 0)
                    {
                        if (auto macro = svc->macro(MacroRef{local_block_index, d}))
                            fields.emplace_back(dist.name + "_", macro->field());
                    }
                    for (const auto &scalar : dist.scalar_views)
                        fields.emplace_back(std::string{}, domain::AnyFieldView(scalar.second));
                }
                return fields;
            };
            targets.push_back(std::move(target));
        }
        return targets;
    }

    /// 一次推导的两个产物：要采样的块，以及这些块对应的输出身份。
    ///
    /// 块号与「要不要带块号」只由分解拓扑决定，和某个块能否采到自有区节点无关：
    /// 空块会被跳过采样，但它的存在仍然让同一 rank 的其余块必须带块号，否则同一
    /// 算例在空块出现与否时产出两套文件名。
    struct SamplingOutputLayout
    {
        std::vector<SampleTarget> targets;
        std::vector<core::Index> block_ids;
        /// rank / distributed / multi_block 三项，块号由 block_ids 逐块给出。
        naming::PieceKey base;
    };

    /// 观察器采样上下文：把目标块或整域视图的坐标换算、宏观场取数与节点枚举
    /// 集中到同一个对象，调用方不再自行推导 halo 偏移与扁平下标。
    class SamplingView
    {
      public:
        SamplingView() = default;

        /// 取当前步的宏观场：只调用目标绑定的入口，表示差异已在实现里收敛。
        std::optional<domain::MacroFieldView> live_macro(const SampleTarget &target) const
        {
            return target.macro ? target.macro() : std::nullopt;
        }

        /// 场快照导出的表示字段视图；入口由表示 codec 提供，缺失时调用方
        /// 退回宏观场视图。
        std::optional<domain::AnyFieldView> live_field_snapshot(const SampleTarget &target) const
        {
            return target.field_snapshot ? target.field_snapshot() : std::nullopt;
        }

        /// 收敛监控的节点表按基线口径回填：本块 index_lists 的流体节点。
        void fill_fluid_nodes(std::vector<SampleTarget> &targets) const
        {
            for (auto &target : targets)
            {
                if (target.block == nullptr || !target.block->index_lists)
                    continue;
                const auto fluid = target.block->index_lists->fluid();
                target.nodes.assign(fluid.begin(), fluid.end());
            }
        }

        /// 目标的存储盒：块目标为含 halo 的内存盒，无块目标为 GridGeometry 盒。
        core::LatticeBox box(const SampleTarget &target) const
        {
            if (target.block != nullptr)
                return block_geometry_of(target).memory_box();
            if (target.grid_geometry)
                return target.grid_geometry->box();
            return {};
        }

        /// 本地存储下标 → 全局格点坐标。越界立即失败，不静默返回原点。
        core::LatticeIndex to_global(const SampleTarget &target, core::Index local_index) const
        {
            if (target.block == nullptr)
            {
                if (!target.grid_geometry)
                    return {};
                const core::Index volume =
                    static_cast<core::Index>(target.grid_geometry->box().volume());
                ASSERT_ENSURE(local_index < volume, InvalidArgument, "Observers.Sampling",
                              "local sample index " + std::to_string(local_index) +
                                  " is outside the global geometry");
                return target.grid_geometry->coords(local_index);
            }
            const domain::BlockGeometry &geometry = block_geometry_of(target);
            const core::Index volume = static_cast<core::Index>(geometry.memory_box().volume());
            ASSERT_ENSURE(local_index < volume, InvalidArgument, "Observers.Sampling",
                          "local sample index " + std::to_string(local_index) +
                              " is outside the block memory");
            const core::LatticeIndex memory = geometry.from_memory_index(local_index);
            return geometry.to_global(memory);
        }

        /// 全局格点在本块自有区的位置；周期候选交给 BlockGeometry 判定，
        /// 不唯一时保持 Ambiguous 状态供调用方报错。
        domain::MemoryLookup to_local(const SampleTarget &target,
                                      const core::LatticeIndex &global_cell) const
        {
            if (target.block == nullptr)
            {
                if (!target.grid_geometry || !target.grid_geometry->box().contains(global_cell))
                    return {};
                domain::MemoryLookup result;
                result.status = domain::MemoryLookupStatus::Found;
                result.index = target.grid_geometry->flat_index(global_cell);
                return result;
            }
            const domain::BlockGeometry &geometry = block_geometry_of(target);
            const domain::MemoryLookup lookup = geometry.to_memory(global_cell);
            if (lookup.status == domain::MemoryLookupStatus::Found &&
                !geometry.contains_inner_memory(geometry.from_memory_index(lookup.index)))
                return {};
            return lookup;
        }

        /// 按全局坐标枚举目标自有区里满足 `pred` 的节点，顺序为 z→y→x 递增。
        template <class Pred>
        std::vector<core::Index> collect_nodes(const SampleTarget &target, Pred &&pred) const
        {
            std::vector<core::Index> nodes;
            if (target.block == nullptr)
            {
                if (!target.grid_geometry)
                    return nodes;
                const domain::GridGeometry &grid = *target.grid_geometry;
                const core::LatticeBox bounds = grid.box();
                for (int global_z = bounds.lo.z; global_z < bounds.hi.z; ++global_z)
                    for (int global_y = bounds.lo.y; global_y < bounds.hi.y; ++global_y)
                        for (int global_x = bounds.lo.x; global_x < bounds.hi.x; ++global_x)
                            if (pred(global_x, global_y, global_z))
                                nodes.push_back(grid.flat_index(
                                    core::LatticeIndex{global_x, global_y, global_z}));
                return nodes;
            }

            const domain::BlockGeometry &geometry = block_geometry_of(target);
            geometry.for_each_inner_cell(
                [&](const core::LatticeIndex &, const core::LatticeIndex &global,
                    core::Index memory_index)
                {
                    if (pred(global.x, global.y, global.z))
                        nodes.push_back(memory_index);
                });
            return nodes;
        }

        /// 目标自有区里的全部节点。
        std::vector<core::Index> collect_inner_nodes(const SampleTarget &target) const
        {
            return collect_nodes(target, [](int, int, int) { return true; });
        }

        /// 装配期不变量：每个 rank 至少拥有一块，且每块都能取到宏观视图。
        void require_macro_views(const SimulationAssembly &sim,
                                 const IObservationServices &services) const
        {
            bool local_ok = !sim.blocks.empty();
            for (const auto &target : make_sample_targets(sim, services))
            {
                if (!live_macro(target))
                {
                    local_ok = false;
                    break;
                }
            }

            const bool global_ok = communication::global_land(local_ok);
            ASSERT_ENSURE(global_ok, ConfigValidationFailed, "Execution.Observers",
                          "every rank must own at least one block and every local "
                          "block must expose a macro view; otherwise part of the "
                          "ranks would skip the observer reductions and hang");
        }

        /// 本 rank 实际推进的格点数：各块自有区（不含 halo、不含相邻块副本）之和。
        ///
        /// 性能吞吐的分母必须是本进程推进的格子数。用全局格点数除以本 rank 的墙钟会
        /// 把吞吐按 rank 数放大，读起来像是每个进程都在推进整张网格。
        core::Index owning_node_count(const SimulationAssembly &sim) const
        {
            core::Index nodes = 0;
            for (const auto &blk : sim.blocks)
                nodes += blk.domain().num_inner_nodes();
            return nodes;
        }

        /// 推导本进程的采样目标与输出布局。观测器只能通过这个入口得到布局，
        /// 避免采样过滤与命名各算一次「有没有多块」。
        SamplingOutputLayout derive_output_layout(const SimulationAssembly &sim,
                                                  const IObservationServices &services) const
        {
            SamplingOutputLayout layout;
            layout.base = naming::local_key(0, naming::multi_block_output(sim));
            for (auto &target : make_sample_targets(sim, services))
            {
                target.nodes = collect_inner_nodes(target);
                if (target.nodes.empty())
                    continue;
                layout.block_ids.push_back(target.block != nullptr ? target.block->block_id()
                                                                   : core::Index(0));
                layout.targets.push_back(std::move(target));
            }
            return layout;
        }

      private:
        static const domain::BlockGeometry &block_geometry_of(const SampleTarget &target)
        {
            ASSERT_ENSURE(target.block_geometry != nullptr, ConfigValidationFailed,
                          "Observers.Sampling", "block sample target has no bound block geometry");
            return target.block_geometry->geometry;
        }
    };

} // namespace opencal::observers
