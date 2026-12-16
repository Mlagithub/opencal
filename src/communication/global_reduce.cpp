// ============================================================================
//  global_reduce.cpp — MPI collective reductions via compi::collectives
// ============================================================================
//
//  All operations delegate to compi::collectives.  No raw MPI calls.
//  When MPI is disabled, the local value is returned unchanged.

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>

#include <array>
#include <cstddef>

#ifdef OPENCAL_ENABLE_MPI
#include <OpenCAL/io/logger.hpp>

#include <compi/compi.h>
#include <compi/collectives.h>
#endif

namespace opencal::communication {

#ifdef OPENCAL_ENABLE_MPI
namespace {
    /// Cached compi Context — avoids repeated for_comm() lookups.
    compi::Context& mpi_ctx() {
        static compi::Context& ctx = compi::Context::for_comm(MPI_COMM_WORLD);
        return ctx;
    }

    /// 一次归约整段缓冲。
    ///
    /// compi 的 allreduce 一定支持标量；是否支持「整段连续缓冲」取决于版本。
    /// 有 (指针, 数量, 算子) 重载时一次归约全部量，否则退回逐元素归约：结果
    /// 相同（每个元素仍是同一算子的全局归约），区别只在集合通信次数，所以
    /// 缺缓冲重载时不要求调用方改代码。
    template <class T>
    void allreduce_buffer(T* data, std::size_t count, MPI_Op op)
    {
        if constexpr (requires(T* p, int n, MPI_Op o) {
                          compi::collectives::allreduce(mpi_ctx(), p, n, o);
                      })
        {
            compi::collectives::allreduce(mpi_ctx(), data,
                                          static_cast<int>(count), op);
        }
        else
        {
            for (std::size_t i = 0; i < count; ++i)
                data[i] = compi::collectives::allreduce(mpi_ctx(), data[i], op);
        }
    }
}  // anon namespace
#endif

core::real_t global_sum(core::real_t local_val) {
#ifdef OPENCAL_ENABLE_MPI
    auto& guard = MpiGuard::instance();
    if (guard.enabled())
        return compi::collectives::allreduce(mpi_ctx(), local_val, MPI_SUM);
#endif
    return local_val;
}

core::real_t global_max(core::real_t local_val) {
#ifdef OPENCAL_ENABLE_MPI
    auto& guard = MpiGuard::instance();
    if (guard.enabled())
        return compi::collectives::allreduce(mpi_ctx(), local_val, MPI_MAX);
#endif
    return local_val;
}

void global_sum_array(core::span<core::real_t> values) {
#ifdef OPENCAL_ENABLE_MPI
    auto& guard = MpiGuard::instance();
    if (guard.enabled() && !values.empty()) {
        // 计数日志：每行对应一次 Allreduce，用来核对「每样本归约次数」。
        OPENCAL_TRACE("global_reduce: SUM count=", values.size());
        allreduce_buffer(values.data(), values.size(), MPI_SUM);
    }
#endif
    (void)values;
}

void global_max_array(core::span<core::real_t> values) {
#ifdef OPENCAL_ENABLE_MPI
    auto& guard = MpiGuard::instance();
    if (guard.enabled() && !values.empty()) {
        OPENCAL_TRACE("global_reduce: MAX count=", values.size());
        allreduce_buffer(values.data(), values.size(), MPI_MAX);
    }
#endif
    (void)values;
}

core::Vector<core::real_t, 3> global_sum_vec(
    const core::Vector<core::real_t, 3>& local)
{
    std::array<core::real_t, 3> values{local[0], local[1], local[2]};
    global_sum_array(core::span<core::real_t>(values.data(), values.size()));
    return {values[0], values[1], values[2]};
}

bool global_land(bool local_val) {
#ifdef OPENCAL_ENABLE_MPI
    auto& guard = MpiGuard::instance();
    if (guard.enabled()) {
        int local_int = local_val ? 1 : 0;
        int global_int = compi::collectives::allreduce(mpi_ctx(), local_int, MPI_LAND);
        return global_int != 0;
    }
#endif
    return local_val;
}

bool global_lor(bool local_val) {
#ifdef OPENCAL_ENABLE_MPI
    auto& guard = MpiGuard::instance();
    if (guard.enabled()) {
        int local_int = local_val ? 1 : 0;
        int global_int = compi::collectives::allreduce(mpi_ctx(), local_int, MPI_LOR);
        return global_int != 0;
    }
#endif
    return local_val;
}

} // namespace opencal::communication
