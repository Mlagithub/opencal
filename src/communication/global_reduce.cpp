// ============================================================================
//  global_reduce.cpp — MPI collective reductions via compi::collectives
// ============================================================================
//
//  All operations delegate to compi::collectives.  No raw MPI calls.
//  When MPI is disabled, the local value is returned unchanged.

#include <OpenCAL/communication/global_reduce.hpp>

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef OPENCAL_ENABLE_MPI
#include <OpenCAL/io/logger.hpp>

#include <compi/collectives.h>
#include <compi/compi.h>
#endif

namespace opencal::communication
{

#ifdef OPENCAL_ENABLE_MPI
    namespace
    {
        /// Cached compi Context — avoids repeated for_comm() lookups.
        compi::Context &mpi_ctx()
        {
            static compi::Context &ctx = compi::Context::for_comm(MPI_COMM_WORLD);
            return ctx;
        }

        /// 一次集合通信拿到所有 rank 的整段缓冲，再在本地折叠。
        ///
        /// compi 的 allreduce 只有标量重载，逐元素调用会让同步次数随观测量线性
        /// 增长。这里用一次 allgatherv 收齐数据（实现上是计数 + 数据两次 MPI
        /// 调用，与量数无关），折叠顺序固定为 rank 升序，保证同一输入可复现。
        ///
        /// 收上来的字节流是「每 rank 一对 TLV 帧」而不是裸 payload 首尾相接，
        /// 帧头必须由解帧器消费；按 payload 长度做整除去推算偏移会把帧头当成
        /// 浮点数折进去，结果静默变成垃圾。解帧与按 rank 升序拼接由
        /// allgather_packed_range 负责。
        template <class T, class Fold>
        void allreduce_packed(T *data, std::size_t count, Fold fold)
        {
            if (count == 0)
                return;

            const std::vector<T> local(data, data + count);
            const std::size_t ranks = static_cast<std::size_t>(mpi_ctx().size());
            const auto all = compi::collectives::allgather_packed_range<T>(mpi_ctx(), local);
            if (all.size() != count * ranks)
                throw std::runtime_error("global_reduce: gathered " + std::to_string(all.size()) +
                                         " values from " + std::to_string(ranks) +
                                         " rank(s), expected " + std::to_string(count * ranks));

            const std::size_t self = static_cast<std::size_t>(mpi_ctx().rank());
            for (std::size_t r = 0; r < ranks; ++r)
            {
                if (r == self)
                    continue;
                const T *remote = all.data() + r * count;
                for (std::size_t i = 0; i < count; ++i)
                    data[i] = fold(data[i], remote[i]);
            }
        }
    } // namespace
#endif

    core::real_t global_sum(core::real_t local_val)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled())
            return compi::collectives::allreduce(mpi_ctx(), local_val, MPI_SUM);
#endif
        return local_val;
    }

    core::real_t global_max(core::real_t local_val)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled())
            return compi::collectives::allreduce(mpi_ctx(), local_val, MPI_MAX);
#endif
        return local_val;
    }

    void global_sum_array(core::span<core::real_t> values)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        // rank 数在所有 rank 上一致，单 rank 时各 rank 会同时走短路分支，结果
        // 与一次只有自身的归约完全相同，省去整段缓冲的打包与收拢。
        if (guard.enabled() && guard.size() > 1 && !values.empty())
        {
            // 计数日志：每行对应一次逻辑归约（一次 allgatherv），用来核对
            // 「每样本集合通信次数」与观测量个数无关。
            OPENCAL_TRACE("global_reduce: SUM packed count=", values.size());
            allreduce_packed(values.data(), values.size(),
                             [](core::real_t a, core::real_t b) { return a + b; });
        }
#endif
        (void)values;
    }

    void global_max_array(core::span<core::real_t> values)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        // 与求和相同：rank 数为 1 时归约是恒等映射，全体 rank 一致短路。
        if (guard.enabled() && guard.size() > 1 && !values.empty())
        {
            OPENCAL_TRACE("global_reduce: MAX packed count=", values.size());
            allreduce_packed(values.data(), values.size(),
                             [](core::real_t a, core::real_t b) { return a > b ? a : b; });
        }
#endif
        (void)values;
    }

    void global_max_array_u64(core::span<std::uint64_t> values)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled() && guard.size() > 1 && !values.empty())
        {
            OPENCAL_TRACE("global_reduce: MAX u64 packed count=", values.size());
            allreduce_packed(values.data(), values.size(),
                             [](std::uint64_t a, std::uint64_t b) { return a > b ? a : b; });
        }
#endif
        (void)values;
    }

    void global_max_array_i64(core::span<std::int64_t> values)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled() && guard.size() > 1 && !values.empty())
        {
            OPENCAL_TRACE("global_reduce: MAX i64 packed count=", values.size());
            allreduce_packed(values.data(), values.size(),
                             [](std::int64_t a, std::int64_t b) { return a > b ? a : b; });
        }
#endif
        (void)values;
    }

    std::vector<char> global_gather_bytes_to_root(std::vector<char> local)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled() && guard.size() > 1)
        {
            auto &ctx = mpi_ctx();
            auto gathered = compi::collectives::gatherv<char>(ctx, 0, local);
            if (ctx.rank() == 0)
                return gathered;
            return {};
        }
#endif
        return local;
    }

    std::vector<char> global_allgather_framed_bytes(const std::vector<char> &local)
    {
        std::vector<char> framed;
        framed.resize(sizeof(std::uint64_t) + local.size());
        const std::uint64_t length = static_cast<std::uint64_t>(local.size());
        std::memcpy(framed.data(), &length, sizeof(length));
        if (!local.empty())
            std::memcpy(framed.data() + sizeof(length), local.data(), local.size());

#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled() && guard.size() > 1)
            return compi::collectives::allgatherv<char>(mpi_ctx(), framed);
#endif
        return framed;
    }

    void global_allgatherv_bytes(const void *send_buffer, int send_bytes, void *recv_buffer,
                                 const std::vector<int> &counts,
                                 const std::vector<int> &displacements)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled() && guard.size() > 1)
        {
            auto &ctx = mpi_ctx();
            (void)ctx.call_mpi(
                [&]()
                {
                    return MPI_Allgatherv(send_buffer, send_bytes, MPI_BYTE, recv_buffer,
                                          counts.data(), displacements.data(), MPI_BYTE,
                                          ctx.comm());
                },
                "MPI_Allgatherv failed (level transfer)");
            return;
        }
#endif
        if (send_bytes > 0 && send_buffer != nullptr && recv_buffer != nullptr)
        {
            const int displacement = displacements.empty() ? 0 : displacements[0];
            std::memcpy(static_cast<char *>(recv_buffer) + displacement, send_buffer,
                        static_cast<std::size_t>(send_bytes));
        }
    }

    core::Vector<core::real_t, 3> global_sum_vec(const core::Vector<core::real_t, 3> &local)
    {
        std::array<core::real_t, 3> values{local[0], local[1], local[2]};
        global_sum_array(core::span<core::real_t>(values.data(), values.size()));
        return {values[0], values[1], values[2]};
    }

    bool global_land(bool local_val)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled())
        {
            int local_int = local_val ? 1 : 0;
            int global_int = compi::collectives::allreduce(mpi_ctx(), local_int, MPI_LAND);
            return global_int != 0;
        }
#endif
        return local_val;
    }

    bool global_lor(bool local_val)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled())
        {
            int local_int = local_val ? 1 : 0;
            int global_int = compi::collectives::allreduce(mpi_ctx(), local_int, MPI_LOR);
            return global_int != 0;
        }
#endif
        return local_val;
    }

    void global_barrier()
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled())
        {
            auto &ctx = mpi_ctx();
            (void)ctx.call_mpi([&ctx]() { return MPI_Barrier(ctx.comm()); }, "MPI_Barrier failed");
        }
#endif
    }

    void global_abort(int code)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled() && guard.size() > 1)
        {
            auto &ctx = mpi_ctx();
            MPI_Abort(ctx.comm(), code);
        }
#endif
        std::abort();
    }

    void verify_halo_key_symmetry(const std::vector<HaloKeySetDigest> &local_digests)
    {
#ifdef OPENCAL_ENABLE_MPI
        auto &guard = MpiGuard::instance();
        if (guard.enabled() && guard.size() > 1)
        {
            // 摘要和长度以 64 位整数传输，避免 f32 构建下 32 位整数超出尾数精度。
            std::vector<std::uint64_t> payload;
            payload.push_back(static_cast<std::uint64_t>(local_digests.size()));
            for (const auto &digest : local_digests)
            {
                payload.push_back(static_cast<std::uint64_t>(digest.peer_rank));
                payload.push_back(static_cast<std::uint64_t>(digest.key_count));
                payload.push_back(digest.digest);
            }
            std::vector<std::uint64_t> prefixed;
            prefixed.push_back(static_cast<std::uint64_t>(payload.size()));
            prefixed.insert(prefixed.end(), payload.begin(), payload.end());

            const auto gathered =
                compi::collectives::allgather_packed_range<std::uint64_t>(mpi_ctx(), prefixed);

            // allgather_packed_range 返回的是已解帧的拼接 payload；每段自带长度
            // 前缀，按段长度逐段消费即可定位每个 rank 的记录。
            const std::size_t rank_count = static_cast<std::size_t>(guard.size());
            std::map<int, std::map<int, std::pair<std::size_t, std::uint64_t>>> records;
            std::size_t cursor = 0;
            for (std::size_t rank = 0; rank < rank_count; ++rank)
            {
                if (cursor >= gathered.size())
                    ASSERT_ENSURE(false, ConfigValidationFailed, "HaloTagSymmetry",
                                  "gathered halo digest stream is shorter than expected");
                const std::size_t length = static_cast<std::size_t>(gathered[cursor++]);
                if (cursor + length > gathered.size())
                    ASSERT_ENSURE(false, ConfigValidationFailed, "HaloTagSymmetry",
                                  "gathered halo digest stream carries a truncated record");
                if (length < 1)
                    ASSERT_ENSURE(false, ConfigValidationFailed, "HaloTagSymmetry",
                                  "gathered halo digest record is empty");
                const std::size_t peer_count = static_cast<std::size_t>(gathered[cursor]);
                if (length != 1 + peer_count * 3)
                    ASSERT_ENSURE(false, ConfigValidationFailed, "HaloTagSymmetry",
                                  "gathered halo digest record has an inconsistent length");
                std::size_t offset = cursor + 1;
                for (std::size_t i = 0; i < peer_count; ++i)
                {
                    const int peer = static_cast<int>(gathered[offset]);
                    const std::size_t keys = static_cast<std::size_t>(gathered[offset + 1]);
                    const std::uint64_t digest_value = gathered[offset + 2];
                    records[static_cast<int>(rank)][peer] = {keys, digest_value};
                    offset += 3;
                }
                cursor += 1 + length - 1;
            }

            for (const auto &[rank, peers] : records)
            {
                for (const auto &[peer, digest] : peers)
                {
                    if (peer < 0 || peer >= static_cast<int>(rank_count) || peer == rank)
                        ASSERT_ENSURE(false, ConfigValidationFailed, "HaloTagSymmetry",
                                      "rank " + std::to_string(rank) +
                                          " reports a halo key set for invalid peer rank " +
                                          std::to_string(peer));
                    const auto reverse_rank = records.find(peer);
                    if (reverse_rank == records.end())
                        ASSERT_ENSURE(false, ConfigValidationFailed, "HaloTagSymmetry",
                                      "rank " + std::to_string(rank) + " communicates with rank " +
                                          std::to_string(peer) +
                                          " but no record exists for that rank");
                    const auto reverse_peer = reverse_rank->second.find(rank);
                    if (reverse_peer == reverse_rank->second.end() ||
                        reverse_peer->second != digest)
                        ASSERT_ENSURE(false, ConfigValidationFailed, "HaloTagSymmetry",
                                      "halo key set between ranks " + std::to_string(rank) +
                                          " and " + std::to_string(peer) +
                                          " is asymmetric (count/hash disagree)");
                }
            }
        }
#endif
        (void)local_digests;
    }

} // namespace opencal::communication
