#pragma once
// ============================================================================
//  observation_services.hpp — representation capabilities for observers
// ============================================================================
//
//  Observers depend on *capabilities*, not on a representation kind:
//
//    1. common capabilities  — macro views (both representations)
//    2. optional extensions  — engine-native quantities (moment today)
//    3. required extensions  — observers such as the spectrum must fail with a
//                              clear error when the capability is absent
//
//  The services object lives in SimulationAssembly and outlives every
//  observer.  Implementations are provided per representation.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>

#include <array>
#include <cstddef>
#include <optional>
#include <ostream>
#include <vector>

namespace opencal::observers {

/// 能谱计算需要的几何与速度分量。主线程把当前层拷进 `velocity`，后台任务
/// 只读这份拷贝，不再触碰引擎缓冲区。
struct MomentSpectrumStage
{
    core::Index nx = 0, ny = 0, nz = 1;
    int dim = 0;
    /// 节点交错布局：velocity[(z*nx*ny + y*nx + x) * dim + d]。
    std::vector<core::real_t> velocity;
};

/// Engine-native quantities that only the moment representation can provide.
class IMomentServices {
public:
    virtual ~IMomentServices() = default;

    /// Total kinetic energy of the committed layer.
    virtual double kinetic_energy() const = 0;

    /// 拷出当前步的速度分量（主线程调用）。能量谱的 FFT 与写盘在后台执行，
    /// 因此这里只负责 staging。
    virtual void stage_spectrum(MomentSpectrumStage& stage) const = 0;

    /// Total wall force over every zone, already reduced across ranks.
    /// Components beyond the lattice dimension are zero.
    virtual std::array<core::real_t, 3> wall_force() const = 0;

    /// Equilibrium part of the wall force (pressure drag).
    virtual std::array<core::real_t, 3> wall_force_pressure() const
    {
        return {core::real_t(0), core::real_t(0), core::real_t(0)};
    }

    /// Non-equilibrium part of the wall force (viscous / shear drag).
    virtual std::array<core::real_t, 3> wall_force_viscous() const
    {
        return {core::real_t(0), core::real_t(0), core::real_t(0)};
    }
};

/// 宏观场的唯一定位：本 rank 的本地块序号 + 该块内的分布序号。
///
/// 两个维度正交，必须分别命名：块号是 sim.blocks 的下标（不是
/// MpiBlockInfo::block_id，跨 rank 不可比），分布号是该块 distributions 的
/// 下标（多相混合物与热对流会生成多个槽位，部分槽位没有宏观场）。任何
/// 单参数形式都只能表达其中一维，必然要在某个实现里被重新解释。
struct MacroRef
{
    std::size_t block = 0;
    std::size_t distribution = 0;
};

/// Capabilities every observer may query.
class IObservationServices {
public:
    virtual ~IObservationServices() = default;

    /// Optional moment extension.  Returns nullptr for other representations.
    virtual const IMomentServices* moment() const { return nullptr; }

    /// 本步的宏观快照，按（块, 分布）定位：块号或分布号越界、该分布没有
    /// 宏观场时返回 std::nullopt。
    ///
    /// 同一个仿真步内的多次调用返回同一份数据，实现方负责按步缓存（力矩表示
    /// 的重建与设备同步因此每步至多一次）。快照只在当前步有效：它指向模拟的
    /// 活动缓冲区或其私有副本，下一步就会被覆盖，所以调用方不得跨步保存返回
    /// 的视图，需要跨步留存时必须自己拷出数值。
    ///
    /// 这里不给默认实参：与下方的单参数入口同时存在时，`macro()` 必须
    /// 无歧义地解析到后者，能力探测依赖这个调用形式。
    virtual std::optional<domain::MacroFieldView>
    macro(MacroRef /*where*/) const
    {
        return std::nullopt;
    }

    /// 第 0 块里 `distribution` 号分布的宏观快照（单块表示的便捷形式）。
    ///
    /// `distribution` 不是块号：每 rank 多块时，逐块采样必须用
    /// macro(MacroRef) 带上目标块的本地序号，固定取第 0 块会让多块采样把
    /// 同一份数据当成每一块的结果。
    ///
    /// 同一仿真步内返回同一份数据，生命周期约束与 macro(MacroRef) 相同。
    virtual std::optional<domain::MacroFieldView>
    macro(std::size_t /*distribution*/ = 0) const
    {
        return std::nullopt;
    }

    /// 第 `block` 块的宏观快照（本 rank 的本地块序号）。
    ///
    /// 只对没有常驻宏观场的表示有意义：常驻宏观场的块由块状态提供视图，这里
    /// 返回空。需要同时指定块与分布时用 macro(MacroRef)。
    virtual std::optional<domain::MacroFieldView>
    macro_for_block(std::size_t /*block*/) const
    {
        return std::nullopt;
    }
};

/// Neutral fallback used before a representation installs its services.
class EmptyObservationServices final : public IObservationServices {};

} // namespace opencal::observers
