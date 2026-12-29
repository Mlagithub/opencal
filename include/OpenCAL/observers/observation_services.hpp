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

namespace opencal::observers
{

    /// 能谱计算需要的几何与速度分量。主线程把当前层拷进 `velocity`，后台任务
    /// 只读这份拷贝，不再触碰引擎缓冲区。
    struct MomentSpectrumStage
    {
        core::Index nx = 0, ny = 0, nz = 1;
        int dim = 0;
        /// 节点交错布局：velocity[(z*nx*ny + y*nx + x) * dim + d]。
        std::vector<core::real_t> velocity;
        /// 分布式路径只回传壳层能量，避免在 rank 0 物化整张全局速度表。
        /// has_shell_energy 为真时 velocity 为空，写盘使用 shell_energy。
        bool has_shell_energy = false;
        int shell_max = 0;
        std::vector<double> shell_energy;
    };

    /// Engine-native quantities that only the moment representation can provide.
    class IMomentServices
    {
      public:
        virtual ~IMomentServices() = default;

        /// Total kinetic energy of the committed layer.
        virtual double kinetic_energy() const = 0;

        /// 拷出当前步的速度分量（主线程调用）。能量谱的 FFT 与写盘在后台执行，
        /// 因此这里只负责 staging。
        virtual void stage_spectrum(MomentSpectrumStage &stage) const = 0;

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
    class IObservationServices
    {
      public:
        virtual ~IObservationServices() = default;

        /// Optional moment extension.  Returns nullptr for other representations.
        ///
        /// 这是引擎原生量（动能、能谱 staging、壁面力），不是层概念的一部分：
        /// 它依赖力矩引擎的块结构与全局归约，不随表示层抽象迁入 `StateLayer`。
        /// 其他表示若将来提供同类量，通过各自的扩展接口返回，不扩 `StateLayer`。
        virtual const IMomentServices *moment() const
        {
            return nullptr;
        }

        /// 本步的宏观快照，按（块, 分布）定位：块号或分布号越界、该分布没有
        /// 宏观场时返回 std::nullopt。
        ///
        /// 同一个仿真步内的多次调用返回同一份数据，实现方负责按步缓存（力矩表示
        /// 的重建与设备同步因此每步至多一次）。快照只在当前步有效：它指向模拟的
        /// 活动缓冲区或其私有副本，下一步就会被覆盖，所以调用方不得跨步保存返回
        /// 的视图，需要跨步留存时必须自己拷出数值。
        ///
        /// 默认地址 {0, 0} 同时承担能力探测：只关心「能不能取到宏观场」的观察器
        /// 用无参调用即可。
        virtual std::optional<domain::MacroFieldView> macro(MacroRef /*where*/ = {}) const
        {
            return std::nullopt;
        }

        /// 表示状态导出的字段视图（用于场快照输出），与 checkpoint 共用同一套
        /// 表示 codec 的字段枚举；没有可用状态时返回空。
        virtual std::optional<domain::AnyFieldView> field_snapshot(MacroRef /*where*/ = {}) const
        {
            return std::nullopt;
        }

        /// 宿主状态被快照整体替换后调用。按 (step, parity) 缓存的结果可能在恢复
        /// 后与键相同却属于旧内容，实现必须撤销这些缓存。
        virtual void state_restored()
        {
        }
    };

    /// Neutral fallback used before a representation installs its services.
    class EmptyObservationServices final : public IObservationServices
    {
    };

} // namespace opencal::observers
