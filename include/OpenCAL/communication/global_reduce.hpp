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

} // namespace opencal::communication
