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
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/observers/output_naming.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <array>
#include <functional>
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
///
/// 宏观场的取数入口在配置期绑定成闭包：PDF 绑定到服务的（块, 分布）地址，
/// 单测绑定到自己的动态视图。采样器因此不再缓存视图，也不需要知道宏观场
/// 来自常驻存储还是每步重建。
struct SampleTarget {
    /// 本块状态：几何、标志场、材质都属于它。单测可为空。
    const SimulationAssembly::BlockState *block = nullptr;
    /// 本块在 sim.blocks 里的序号（本地序号，不是 MpiBlockInfo::block_id）。
    std::size_t block_index = 0;
    /// 块内分布序号。PDF 多分布时非 0；力矩恒 0。
    std::size_t distribution = 0;
    /// 无块目标（单测）的视图尺寸，用于坐标换算与节点枚举。
    std::array<core::Index, 3> shape{0, 0, 1};
    /// 本块参与采样/统计的本地内存下标；空表示「整个视图」，只留给没有块状态
    /// 的目标。收敛监控在编译期按流体节点回填，其余采样器展开成具体下标。
    std::vector<core::Index> nodes;
    /// 本块本步的宏观场入口。为空表示该目标不提供宏观场。
    std::function<std::optional<domain::MacroFieldView>()> macro;
    /// 该片的附加数组：副分布宏观场（前缀为分布名）与块上的标量场，只由
    /// 快照消费。为空表示该片没有附加字段。
    std::function<std::vector<std::pair<std::string, domain::AnyFieldView>>()>
        extras;
};

/// 全局格点数。串行与 MPI 都在装配阶段填了 global_domain，这里只负责取用。
inline std::array<core::Index, 3> global_dims(const SimulationAssembly &sim)
{
    return {sim.global_domain.Nx, sim.global_domain.Ny,
            sim.global_domain.Nz == 0 ? core::Index(1) : sim.global_domain.Nz};
}

/// 每块取一份宏观场入口。闭包捕获服务的指针：服务对象由装配体持有，寿命
/// 长于全部观察器，绑定只发生在配置期。
///
/// 没有块列表的表示（力矩）整张网格就是唯一块，唯一入口按 (0, 0) 回答。
inline std::vector<SampleTarget>
make_sample_targets(const SimulationAssembly &sim,
                    const IObservationServices &services)
{
    std::vector<SampleTarget> targets;
    if (sim.blocks.empty())
    {
        SampleTarget target;
        const IObservationServices *svc = &services;
        // 闭包由目标自己的（块, 分布）构造：字段与取数地址只有一个来源。
        target.macro = [svc, block_index = target.block_index,
                        distribution = target.distribution]() {
            return svc->macro(MacroRef{block_index, distribution});
        };
        targets.push_back(std::move(target));
        return targets;
    }

    targets.reserve(sim.blocks.size());
    for (std::size_t bi = 0; bi < sim.blocks.size(); ++bi)
    {
        const auto &blk = sim.blocks[bi];
        SampleTarget target;
        target.block = &blk;
        target.block_index = bi;
        const IObservationServices *svc = &services;
        target.macro = [svc, block_index = target.block_index,
                        distribution = target.distribution]() {
            return svc->macro(MacroRef{block_index, distribution});
        };
        target.extras = [svc, bi, block = &blk]() {
            // 数组顺序与逐分布遍历一致：每块的标量场紧跟在该分布的宏观场
            // 之后，主分布的宏观场由 PieceSpec 单独提供。
            std::vector<std::pair<std::string, domain::AnyFieldView>> fields;
            for (std::size_t d = 0; d < block->distributions.size(); ++d) {
                const auto &dist = block->distributions[d];
                if (d > 0) {
                    if (auto macro = svc->macro(MacroRef{bi, d}))
                        fields.emplace_back(dist.name + "_", macro->field());
                }
                for (const auto &scalar : dist.scalar_views)
                    fields.emplace_back(std::string{},
                                        domain::AnyFieldView(scalar.second));
            }
            return fields;
        };
        targets.push_back(std::move(target));
    }
    return targets;
}

/// 取当前步的宏观场：只调用目标绑定的入口，表示差异已在实现里收敛。
inline std::optional<domain::MacroFieldView>
live_macro(const SampleTarget &target)
{
    return target.macro ? target.macro() : std::nullopt;
}

/// 收敛监控的节点表按基线口径回填：本块 index_lists 的流体节点。
///
/// 残差与平均能量只能覆盖流体节点。空节点表会退回整块视图，把 halo（相邻块
/// 的副本）与固壁（没有物理速度）一起计入：串行时 halo 为零掩盖了问题，多
/// rank 时同一个格子随分解被重复统计，残差随分解方式漂移。
///
/// 没有块状态的目标（力矩）在构造时已自带内核内部节点表，这里只处理块目标。
inline void fill_fluid_nodes(std::vector<SampleTarget> &targets)
{
    for (auto &target : targets)
    {
        if (target.block == nullptr || !target.block->index_lists)
            continue;
        const auto fluid = target.block->index_lists->fluid();
        target.nodes.assign(fluid.begin(), fluid.end());
    }
}

/// 装配期不变量：每个 rank 至少拥有一块，且每块都能取到宏观视图。
///
/// 采样器在拿不到任一块的视图时会整次本地返回，而其他 rank 继续进入
/// Allreduce；只要各 rank 的装配不一致，这一步就会挂死。这里用一次全局
/// 与归约把「本 rank 能否完整采样」变成所有 rank 共同的判定：不一致直接
/// 以配置错误失败，而不是留到运行期才发现。
inline void require_macro_views_everywhere(
    const SimulationAssembly &sim, const IObservationServices &services)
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

/// 本地内存下标 → 全局格点坐标。
inline void target_global_coords(const SampleTarget &target, core::Index idx,
                                 int &gx, int &gy, int &gz)
{
    if (target.block == nullptr)
    {
        const core::Index nx = target.shape[0] == 0 ? 1 : target.shape[0];
        const core::Index ny = target.shape[1] == 0 ? 1 : target.shape[1];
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
        const core::Index nx = target.shape[0];
        const core::Index ny = target.shape[1];
        const core::Index nz = target.shape[2];
        if (nz == 0)
            return std::nullopt;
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
        const core::Index nx = target.shape[0];
        const core::Index ny = target.shape[1];
        const core::Index nz = target.shape[2];
        if (nx == 0 || ny == 0 || nz == 0)
            return nodes;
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

/// 本 rank 实际推进的格点数：各块自有区（不含 halo、不含相邻块副本）之和。
///
/// 性能吞吐的分母必须是本进程推进的格子数。用全局格点数除以本 rank 的墙钟会
/// 把吞吐按 rank 数放大，读起来像是每个进程都在推进整张网格。
inline core::Index owning_node_count(const SimulationAssembly &sim)
{
    core::Index nodes = 0;
    for (const auto &blk : sim.blocks)
        nodes += blk.domain().num_inner_nodes();
    return nodes;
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

/// 推导本进程的采样目标与输出布局。观测器只能通过这个入口得到布局，
/// 避免采样过滤与命名各算一次「有没有多块」。
inline SamplingOutputLayout
derive_output_layout(const SimulationAssembly &sim,
                     const IObservationServices &services)
{
    SamplingOutputLayout layout;
    layout.base = naming::local_key(0, naming::multi_block_output(sim));
    for (auto &target : make_sample_targets(sim, services))
    {
        target.nodes = collect_inner_nodes(target);
        if (target.nodes.empty())
            continue;
        layout.block_ids.push_back(target.block != nullptr
                                       ? target.block->block_id()
                                       : core::Index(0));
        layout.targets.push_back(std::move(target));
    }
    return layout;
}

} // namespace opencal::observers
