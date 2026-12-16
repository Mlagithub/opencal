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

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace opencal::observers {

/// 节点是否属于某个 zone。
///
/// 材质编号在材质装配阶段已从 zone 顺序号改写为材质表下标（材质按 zone 名
/// 注册），所以拿 zone 序号比对永远对不上；只能按材质名比对。同一个材质名
/// 被多个 zone 共用时，这几块壁面也分不开，这与材质表本身的粒度一致。
inline bool node_in_zone(const SimulationAssembly::BlockState &block,
                         core::Index idx,
                         const preprocessing::ZoneDescriptor &zone)
{
    if (block.material_table == nullptr || idx >= block.material_ids.size())
        return false;
    const int16_t mid = block.material_ids[idx];
    if (mid < 0 ||
        static_cast<std::size_t>(mid) >= block.material_table->size())
        return false;
    const std::string key =
        zone.material_name.empty() ? zone.name : zone.material_name;
    return (*block.material_table)[static_cast<std::size_t>(mid)].name == key;
}

/// 本 rank 上一块要采样的范围：块视图加上块内的本地内存下标。
/// 单测可以直接摆一个没有块、只有视图的目标，此时视图本身就是整块。
struct SampleTarget {
    const SimulationAssembly::BlockState *block = nullptr;
    std::optional<domain::MacroFieldView> view;
    std::vector<core::Index> nodes;
};

/// 全局格点数。串行与 MPI 都在装配阶段填了 global_domain，这里只负责取用。
inline std::array<core::Index, 3> global_dims(const SimulationAssembly &sim)
{
    return {sim.global_domain.Nx, sim.global_domain.Ny,
            sim.global_domain.Nz == 0 ? core::Index(1) : sim.global_domain.Nz};
}

/// 每块取一份宏观场视图。PDF 的宏观场由装配层原地更新，视图一直有效；
/// 力矩表示没有常驻宏观场（视图留空），由 services 在采样时现算。
inline std::vector<SampleTarget> make_sample_targets(SimulationAssembly &sim)
{
    std::vector<SampleTarget> targets;
    targets.reserve(sim.blocks.size());
    for (auto &blk : sim.blocks)
    {
        SampleTarget target;
        target.block = &blk;
        if (!blk.distributions.empty())
            target.view = blk.distributions.front().macro_field();
        targets.push_back(std::move(target));
    }
    return targets;
}

/// 取当前步的宏观场。PDF 的视图一直有效；力矩表示每次调用现算，只有单块
/// （力矩表示按唯一块编译）时才有对应的视图可返回。
inline std::optional<domain::MacroFieldView>
live_macro(const SampleTarget &target, const IObservationServices *services)
{
    if (target.view)
        return target.view;
    if (services != nullptr)
        return services->macro(0);
    return std::nullopt;
}

/// 收敛监控的每块输入：本块宏观场入口加上本块流体节点表。
///
/// 分解把一个物理场拆到多块、多 rank 上，残差必须覆盖本 rank 的全部块，不能
/// 只拿第一块代表全局。节点表只取本块的流体节点：halo 是相邻块的副本，计入
/// 会把同一个格子统计两遍，固壁节点也没有物理速度。
inline std::vector<MacroSample> make_macro_samples(SimulationAssembly &sim)
{
    std::vector<MacroSample> samples;
    samples.reserve(sim.blocks.size());
    for (auto &blk : sim.blocks)
    {
        MacroSample sample;
        if (!blk.distributions.empty())
        {
            const SimulationAssembly::BlockState *block = &blk;
            sample.view = [block]() -> std::optional<domain::MacroFieldView> {
                return block->distributions[0].macro_field();
            };
        }
        if (blk.index_lists)
        {
            const auto fluid = blk.index_lists->fluid();
            sample.nodes.assign(fluid.begin(), fluid.end());
        }
        samples.push_back(std::move(sample));
    }
    return samples;
}

/// 本地内存下标 → 全局格点坐标。
inline void target_global_coords(const SampleTarget &target, core::Index idx,
                                 int &gx, int &gy, int &gz)
{
    if (target.block == nullptr)
    {
        const core::Index nx = target.view ? target.view->nx() : 1;
        const core::Index ny = target.view ? target.view->ny() : 1;
        gz = static_cast<int>(idx / (nx * ny));
        gy = static_cast<int>((idx / nx) % ny);
        gx = static_cast<int>(idx % nx);
        return;
    }
    const auto dom = target.block->domain();
    int li, lj, lk;
    dom.index_to_coord(idx, li, lj, lk);
    dom.local_to_global(li - dom.halo_x(), lj - dom.halo_y(),
                        lk - dom.halo_z(), gx, gy, gz);
}

/// 全局格点在本块的位置。返回 nullopt 表示不归本块：块的自有区互不重叠，
/// halo 层也不参与，所以一个格点最多命中一块。
inline std::optional<core::Index>
sample_index_at(const SampleTarget &target, int gx, int gy, int gz)
{
    if (target.block == nullptr)
    {
        if (!target.view)
            return std::nullopt;
        const core::Index nx = target.view->nx();
        const core::Index ny = target.view->ny();
        const core::Index nz = target.view->nz();
        if (gx < 0 || gy < 0 || gz < 0 ||
            static_cast<core::Index>(gx) >= nx ||
            static_cast<core::Index>(gy) >= ny ||
            static_cast<core::Index>(gz) >= nz)
            return std::nullopt;
        return static_cast<core::Index>(gx) +
               nx * (static_cast<core::Index>(gy) +
                     ny * static_cast<core::Index>(gz));
    }

    const auto dom = target.block->domain();
    // 内存下标 = 全局坐标 - 块内区起点 + halo：inner_begin 本身就是 halo 厚度，
    // 不能把 global_to_local 的“减去偏移即内存下标”口径用在这里。
    const int li = gx - static_cast<int>(dom.off_x()) + dom.halo_x();
    const int lj = gy - static_cast<int>(dom.off_y()) + dom.halo_y();
    const int lk = gz - static_cast<int>(dom.off_z()) + dom.halo_z();
    if (li < static_cast<int>(dom.inner_x_begin()) ||
        li >= static_cast<int>(dom.inner_x_end()))
        return std::nullopt;
    if (lj < static_cast<int>(dom.inner_y_begin()) ||
        lj >= static_cast<int>(dom.inner_y_end()))
        return std::nullopt;
    if (lk < static_cast<int>(dom.inner_z_begin()) ||
        lk >= static_cast<int>(dom.inner_z_end()))
        return std::nullopt;
    return dom.coord_to_index(li, lj, lk);
}

/// 按全局坐标枚举一块自有区里满足 `pred` 的节点，顺序为 z→y→x 递增。
template <class Pred>
std::vector<core::Index> collect_nodes(const SampleTarget &target, Pred &&pred)
{
    std::vector<core::Index> nodes;
    if (target.block == nullptr)
    {
        if (!target.view)
            return nodes;
        const core::Index nx = target.view->nx();
        const core::Index ny = target.view->ny();
        const core::Index nz = target.view->nz();
        for (core::Index gz = 0; gz < nz; ++gz)
            for (core::Index gy = 0; gy < ny; ++gy)
                for (core::Index gx = 0; gx < nx; ++gx)
                    if (pred(static_cast<int>(gx), static_cast<int>(gy),
                             static_cast<int>(gz)))
                        nodes.push_back(gx + nx * (gy + ny * gz));
        return nodes;
    }

    const auto dom = target.block->domain();
    for (core::Index lk = dom.inner_z_begin(); lk < dom.inner_z_end(); ++lk)
        for (core::Index lj = dom.inner_y_begin(); lj < dom.inner_y_end(); ++lj)
            for (core::Index li = dom.inner_x_begin(); li < dom.inner_x_end(); ++li)
            {
                int gx, gy, gz;
                dom.local_to_global(static_cast<int>(li) - dom.halo_x(),
                                    static_cast<int>(lj) - dom.halo_y(),
                                    static_cast<int>(lk) - dom.halo_z(),
                                    gx, gy, gz);
                if (pred(gx, gy, gz))
                    nodes.push_back(dom.coord_to_index(li, lj, lk));
            }
    return nodes;
}

/// 一块自有区里的全部节点。
inline std::vector<core::Index> collect_inner_nodes(const SampleTarget &target)
{
    return collect_nodes(target, [](int, int, int) { return true; });
}

} // namespace opencal::observers
