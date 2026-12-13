#pragma once
// ============================================================================
//  moment_gpu.hpp — Moment 表示的设备侧两段式内核接口（S1/S2）
// ============================================================================
//
//  范围：设备侧 moment 存储 + collide 内核 + gather_tile 内核 + cut-link 壁
//  面内核 + 非周期面补丁内核，支持任意固体几何（含 cut link）与入口/出口。
//
//  两段式与 CPU 的 MomentRelaxationKernel 一一对应：
//
//    collide    节点局部：读 (rho, u, Pi) 当前层，把松弛后的 Pi 写进全局
//               pi_post（分量主序）与每点 omega_eff；固体点跳过。
//    gather_tile 邻居拉取：一个 block 负责一块 tile，先把 tile 及其 halo 的
//               （rho, u, Pi_post）搬进 shared 重建项缓存，再按方向累加
//               (rho, rho*u, 二阶矩) 写下一层；源点是固体的方向不计入，
//               由壁面内核补上反弹贡献。非周期面上越界的 halo 单元与固体
//               同义（不可用），面节点本身照常由 gather 写。
//    cut_link wall 每个 cut link 重建一次反弹值，把它的矩贡献加到目标点的
//               下一层，并把动量交换（壁面力）按 zone 归约回宿主。
//    patch      非周期面的入口/零梯度/对流出口：一步一条记录写下一层的一个
//               节点，与 CPU 的 post_stream 同序（壁面之后）。
//
//  关键约束（与 CPU 侧一致）：**不落全局 f_post**。CPU 为了少算一次三阶项
//  缓存了 Q×N 的分布；GPU 上那是 3.4 GB（128³, D3Q19），并且带宽翻倍，
//  所以这里把“重建一个点”的输入（10 个量）放进 shared，方向循环内现场
//  投影。halo 单元的输入直接从全局读，不回写。
//
//  存储布局：每一层都按分量主序存放，分量间步长 stride（宿主 padded_nodes，
//  与 MomentView 一致），因此宿主层与设备层可以整块 memcpy 对应。
//
//  宿主同步策略（S1）：
//    - collide/gather 之间的数据全部留在设备上，逐步只回传一个分歧标志；
//    - 观测/导出/检查点通过 HOMEEngine::sync_to_host() 拉完整当前层。
//  这样热循环里没有逐步的整网格 D2H。
//
//  本头文件不包含 CUDA 头：设备实现（.cu）与“未开 CUDA”的桩（.cpp）分别
//  提供 make_moment_gpu_engine。

#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/types.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace opencal::backend {

/// 设备侧碰撞规则。Cumulant 依赖完整的 cumulant 变换，属于后续阶段。
enum class MomentGpuCollision {
    Bgk,
    CentralMoment,
};

/// 建内核所需的全部几何与物理参数。全部由 HOMEEngine::enable_gpu() 从
/// 已有配置里抄出来，内核不读配置文件。
struct MomentGpuConfig {
    int nx = 1;
    int ny = 1;
    int nz = 1;
    std::array<bool, 3> periodic{true, true, true};
    int dimension = 3;    ///< 2 或 3，决定 kernel 的维度分支
    int q = 19;           ///< 9 / 19 / 27，决定 lattice
    int n_macro = 4;      ///< 1 + D
    int n_pi = 6;         ///< D(D+1)/2
    core::Index num_nodes = 0;
    core::Index stride = 0; ///< 每个分量的宿主/设备步长（padded_nodes）
    int reconstruction_order = 3;
    MomentGpuCollision collision = MomentGpuCollision::Bgk;
    core::real_t omega = 1.0;
    std::array<core::real_t, 3> body_force{};

    /// 固体位图（num_nodes 项，0 = 流体）与 cut link 表。构造时整块拷到
    /// 设备；几何在建引擎之后不再变化，所以不需要逐步同步。
    const std::uint8_t *solid = nullptr;
    const core::SurfaceData *links = nullptr;
    std::size_t num_links = 0;

    /// 壁面力的宿主落点：(1 + force_zones) 条记录，每条 3*D + 3 个分量
    /// （force、pressure、viscous、moment）。记录 0 是总计，记录 1 + z 是
    /// zone z。缓冲由调用方持有，生命周期覆盖引擎。
    core::real_t *wall_force = nullptr;
    int force_zones = 0;
};

/// 设备引擎镜像的宿主两层。指针由 MomentStorage 持有，生命周期覆盖引擎，
/// 每个数组都是分量主序、每分量 stride 个元素。
struct MomentGpuHostLayers {
    core::real_t *macro[2] = {nullptr, nullptr};
    core::real_t *pi[2] = {nullptr, nullptr};
};

/// 设备侧的一个非周期面条件条目：一条记录一个节点，每步写下一层的该点。
/// 三种条件共用同一套字段，`kind` 选出实际算式；语义逐行对应宿主侧的
/// VelocityInlet / ZeroGradientOutlet / ConvectiveOutlet 的 post_stream。
struct MomentGpuPatch {
    enum Kind : int {
        VelocityInlet = 0,
        ZeroGradientOutlet = 1,
        ConvectiveOutlet = 2,
    };

    int kind = VelocityInlet;
    core::Index node = 0;
    core::Index donor = 0;   ///< 梯度型条件的取样点（interior）
    bool has_donor = false;
    std::array<core::real_t, 3> velocity{};
    core::real_t rho = 1;
    core::real_t coefficient = 1; ///< 仅 ConvectiveOutlet 使用
};

/// 内容比较：设备引擎用它跳过重复上传（补丁只在注册边界时变一次）。
inline bool operator==(const MomentGpuPatch &a, const MomentGpuPatch &b)
{
    return a.kind == b.kind && a.node == b.node && a.donor == b.donor &&
           a.has_donor == b.has_donor && a.velocity == b.velocity &&
           a.rho == b.rho && a.coefficient == b.coefficient;
}

/// 设备侧 moment 引擎。纯虚接口是为了让 HOMEEngine（宿主头文件模板，
/// 也会在未开 CUDA 的 TU 里实例化）不需要看见 CUDA 类型。
class MomentGpuEngine {
public:
    virtual ~MomentGpuEngine() = default;

    /// 宿主当前层 -> 设备当前层。宿主持有最新状态时（初始化、外力复位）
    /// 在第一次 collide 之前调用。
    virtual void upload_current() = 0;

    /// 第一段：设备当前层 -> pi_post / omega_eff。
    virtual void collide() = 0;

    /// 第二段：设备当前层 + pi_post -> 设备下一层。
    virtual void gather() = 0;

    /// 等待设备完成，并把“本步发散”标志取回宿主；发散时把下一层整体回写，
    /// 好让 MomentScheme 的有限性检查看到 NaN 并拒绝提交这一步。有 cut link
    /// 时顺带把归约好的壁面力写进配置里的 wall_force 缓冲。
    virtual void download_next() = 0;

    /// 当前层整体回写宿主（观测、导出、检查点）。
    virtual void download_current() = 0;

    /// 设备双缓冲翻转，与宿主 MomentStorage::swap 同步发生。
    virtual void swap() = 0;

    /// 外力在每次 launch 时按值传入，因此只需更新配置。
    virtual void set_body_force(const std::array<core::real_t, 3> &force) = 0;

    /// 移动壁速度，按 zone 顺序（每项 3 个分量，未使用的轴为 0）。壁面可以
    /// 在引擎挂上之后才注册，所以每次 stream 之前由宿主传一份；内容没变时
    /// 设备侧不重传。
    virtual void set_zone_wall_velocity(
        const std::vector<std::array<core::real_t, 3>> &velocity) = 0;

    /// 非周期面补丁。内容不变时不重传，与移动壁速度同样的比较策略；补丁在
    /// gather 末尾（壁面内核之后）应用，对应宿主的 Stream → ApplyBoundary。
    virtual void set_patches(const std::vector<MomentGpuPatch> &patches) = 0;

    /// 最近一次 download_next() 看到的发散标志。
    virtual bool diverged() const = 0;

    /// 人读的标识（lattice / order / collision），用于启动日志。
    virtual const char *name() const = 0;
};

/// 创建设备引擎。未编译 CUDA、或没有可用设备、或内存不足时返回 nullptr 并
/// 在 error 里给出原因；调用方（HOMEEngine::enable_gpu）负责把原因报给用户。
std::unique_ptr<MomentGpuEngine> make_moment_gpu_engine(
    const MomentGpuConfig &config, const MomentGpuHostLayers &layers,
    std::string &error);

} // namespace opencal::backend
