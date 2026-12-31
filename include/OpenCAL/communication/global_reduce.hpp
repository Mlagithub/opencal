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

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace opencal::communication
{

    /// Global sum reduction (MPI_SUM) via compi::collectives::allreduce.
    core::real_t global_sum(core::real_t local_val);

    /// Global maximum reduction (MPI_MAX) via compi::collectives::allreduce.
    core::real_t global_max(core::real_t local_val);

    /// 就地求和：每个元素独立取全局和，一次集合通信。
    /// 数据必须连续且各 rank 长度相同；折叠顺序固定为 rank 升序，结果可复现。
    void global_sum_array(core::span<core::real_t> values);

    /// 就地取全局最大值：每个元素独立取全局最大，一次集合通信。
    void global_max_array(core::span<core::real_t> values);

    /// Exact 64-bit unsigned array max reduction (safe for step/parity metadata
    /// regardless of core::real_t precision).
    void global_max_array_u64(core::span<std::uint64_t> values);

    /// Exact 64-bit signed array max reduction.
    void global_max_array_i64(core::span<std::int64_t> values);

    /// 把各 rank 的字节载荷汇总到 rank 0；非 0 rank 返回空。每个 rank 的
    /// 载荷可以不等长，接收端按各段前缀长度顺序解析。
    std::vector<char> global_gather_bytes_to_root(std::vector<char> local);

    /// 把所有 rank 的变长字节载荷拼成一段连续缓冲，每段前带 64 位长度前缀，
    /// 顺序为 rank 升序。只用于冷路径的元数据同步，不进入逐步热循环。
    std::vector<char> global_allgather_framed_bytes(const std::vector<char> &local);

    /// 定长布局的字节 allgatherv：各 rank 的发送长度与接收偏移由调用方预先
    /// 算好且在所有 rank 上一致，接收缓冲由调用方持有并可跨步复用。
    void global_allgatherv_bytes(const void *send_buffer, int send_bytes, void *recv_buffer,
                                 const std::vector<int> &counts,
                                 const std::vector<int> &displacements);

    /// Global sum reduction for 3D vectors — one allreduce over the three
    /// components instead of one call per component.
    core::Vector<core::real_t, 3> global_sum_vec(const core::Vector<core::real_t, 3> &local);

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

    /// 终止整个作业并以 `code` 退出。
    ///
    /// 一个 rank 遇到无法继续的异常时，其余 rank 会停在下一个集合通信上直到
    /// 作业超时；调用本函数让所有 rank 一起以非零码退出。未启用 MPI 或只有一个
    /// rank 时退化为 std::abort()。
    [[noreturn]] void global_abort(int code);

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
