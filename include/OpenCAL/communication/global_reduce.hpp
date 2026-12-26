#pragma once
// ============================================================================
//  global_reduce.hpp — MPI collective reductions (delegates to compi)
// ============================================================================
//
//  All reduction operations use compi::collectives — no raw MPI calls.
//  This keeps OpenCAL compliant with the architectural rule that compi
//  is the sole MPI abstraction layer.
//
//  一次观测采样里的多个标量必须合并成一次集合通信：每个 Allreduce 都是一次
//  全局同步，逐量归约会随观测量线性放大同步次数。数组版本把同一归约算子的
//  全部量打包一次发出去（compi 的 allreduce 只有标量重载，缓冲版本走一次
//  allgatherv，再在本地按 rank 顺序折叠）。

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace opencal::communication {

/// Global sum reduction (MPI_SUM) via compi::collectives::allreduce.
core::real_t global_sum(core::real_t local_val);

/// Global maximum reduction (MPI_MAX) via compi::collectives::allreduce.
core::real_t global_max(core::real_t local_val);

/// 就地求和：每个元素独立取全局和，一次集合通信。
/// 数据必须连续且各 rank 长度相同；折叠顺序固定为 rank 升序，结果可复现。
void global_sum_array(core::span<core::real_t> values);

/// 就地取全局最大值：每个元素独立取全局最大，一次集合通信。
void global_max_array(core::span<core::real_t> values);

/// Global sum reduction for 3D vectors — one allreduce over the three
/// components instead of one call per component.
core::Vector<core::real_t, 3> global_sum_vec(
    const core::Vector<core::real_t, 3>& local);

/// Global logical-AND reduction (MPI_LAND) via compi::collectives::allreduce.
/// Returns true only if ALL ranks contribute true.
/// Used for convergence: all ranks must reach steady state.
bool global_land(bool local_val);

/// Global logical-OR reduction (MPI_LOR) via compi::collectives::allreduce.
/// Returns true if ANY rank contributes true.
/// Used for divergence: any rank detecting instability stops all.
bool global_lor(bool local_val);

/// 显式全局屏障：所有 rank 完成收尾与集合通信后才允许继续。
///
/// 未启用 MPI 时为空操作；启用 MPI 时经 compi 的 Context 调用 MPI_Barrier，
/// 不直接触碰 MPI 头文件。用于收尾末尾，保证各 rank 不会在别的 rank 还在
/// 写盘或归约时提前析构 MpiEnvironment 触发 MPI_Finalize。
void global_barrier();

/// 每个 rank 的 halo key 集合摘要，用于跨 rank 对称性校验。
struct HaloKeySetDigest
{
    int peer_rank = 0;
    std::size_t key_count = 0;
    std::uint64_t digest = 0;
};

/// 校验所有 rank 报告的 peer key 集合摘要互相对称。
///
/// 每个通信对 (a, b) 要求 a 发往 b 与 b 发往 a 的 tag key 集合计数和摘要
/// 完全一致；不一致说明两侧 halo 规划不对称，会在 tag 分配阶段错位。所有
/// rank 都参与集合通信并得到相同结论，因此要么全体通过，要么全体抛出同一条
/// 配置错误。未启用 MPI 或只有一个 rank 时不执行校验。
void verify_halo_key_symmetry(const std::vector<HaloKeySetDigest> &local_digests);

} // namespace opencal::communication
