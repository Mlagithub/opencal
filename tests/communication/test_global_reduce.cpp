// ============================================================================
//  test_global_reduce.cpp — 数组归约原语
// ============================================================================
//
//  观测采样把同一算子的多个量打包成一次 Allreduce；打包本身不能改变数值。
//  没有其他 rank 时归约必须是恒等映射，这里固定住这个契约。
//
//  多 rank 的打包路径必须单独覆盖：收上来的字节流是「每 rank 一对 TLV 帧」，
//  按 payload 长度整除去推算偏移会把帧头当成浮点数折进结果，而单进程下走
//  的是恒等分支，对这类错误毫无鉴别力。用 `mpiexec -n 2` 启动同一个测试
//  二进制即可跑通真实归约；单进程运行时该用例跳过。

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

#ifdef OPENCAL_ENABLE_MPI
#include <OpenCAL/communication/mpi_environment.hpp>
#endif

#include <gtest/gtest.h>

#include <array>

namespace
{

    using opencal::core::real_t;
    using opencal::core::span;

    TEST(GlobalReduce, SumArrayKeepsEveryElementWithoutOtherRanks)
    {
        std::array<real_t, 3> values{real_t(1), real_t(-2), real_t(0.5)};
        opencal::communication::global_sum_array(span<real_t>(values.data(), values.size()));

        EXPECT_EQ(values[0], real_t(1));
        EXPECT_EQ(values[1], real_t(-2));
        EXPECT_EQ(values[2], real_t(0.5));
    }

    TEST(GlobalReduce, MaxArrayKeepsEveryElementWithoutOtherRanks)
    {
        std::array<real_t, 2> values{real_t(-1), real_t(3)};
        opencal::communication::global_max_array(span<real_t>(values.data(), values.size()));

        EXPECT_EQ(values[0], real_t(-1));
        EXPECT_EQ(values[1], real_t(3));
    }

    TEST(GlobalReduce, MaxArrayU64PreservesStepsAboveFp32Precision)
    {
        const std::uint64_t big_step = (std::uint64_t{1} << 25) + std::uint64_t{123};
        const std::uint64_t parity = 1;
        std::array<std::uint64_t, 4> values{big_step, ~big_step, parity, ~parity};
        opencal::communication::global_max_array_u64(
            span<std::uint64_t>(values.data(), values.size()));

        EXPECT_EQ(values[0], big_step);
        EXPECT_EQ(values[1], ~big_step);
        EXPECT_EQ(values[2], parity);
        EXPECT_EQ(values[3], ~parity);
    }

    TEST(GlobalReduce, EmptyArrayIsAccepted)
    {
        std::array<real_t, 1> values{real_t(7)};
        opencal::communication::global_sum_array(span<real_t>(values.data(), 0));
        opencal::communication::global_max_array(span<real_t>(values.data(), 0));

        EXPECT_EQ(values[0], real_t(7));
    }

    TEST(GlobalReduce, VectorSumGoesThroughThePackedPath)
    {
        const opencal::core::Vector<real_t, 3> local{real_t(1), real_t(2), real_t(3)};
        const auto global = opencal::communication::global_sum_vec(local);

        EXPECT_EQ(global[0], local[0]);
        EXPECT_EQ(global[1], local[1]);
        EXPECT_EQ(global[2], local[2]);
    }

#ifdef OPENCAL_ENABLE_MPI

    namespace
    {

        /// 进程级 MPI 环境：`mpiexec -n 2` 下两个 rank 都进入集合通信。
        ///
        /// 只在本文件的用例里按需构造，因此构建期 gtest 的用例列举（不跑测试体）
        /// 不会初始化 MPI。
        const opencal::communication::MpiGuard &ensure_mpi()
        {
            static opencal::communication::MpiEnvironment environment;
            return opencal::communication::MpiGuard::instance();
        }

        /// 每 rank 的输入：前两个分量为求和量，第三个分量为最大值量。
        /// 取三个元素是为了让「帧头被当 payload」的偏移推算成立：两 rank 的帧总长
        /// 恰好是 payload 长度的整数倍，读错时不会抛异常，只会静默给出错误结果。
        std::array<real_t, 3> rank_input(int rank)
        {
            if (rank == 0)
                return {real_t(1), real_t(10), real_t(-4)};
            return {real_t(2), real_t(5), real_t(7)};
        }

    } // namespace

    TEST(GlobalReduce, PackedSumCrossesRanks)
    {
        const auto &mpi = ensure_mpi();
        if (mpi.size() != 2)
            GTEST_SKIP() << "run this case through mpiexec -n 2";

        std::array<real_t, 3> values = rank_input(mpi.rank());
        opencal::communication::global_sum_array(span<real_t>(values.data(), values.size()));

        EXPECT_EQ(values[0], real_t(3));
        EXPECT_EQ(values[1], real_t(15));
        EXPECT_EQ(values[2], real_t(3));
    }

    TEST(GlobalReduce, PackedMaxCrossesRanks)
    {
        const auto &mpi = ensure_mpi();
        if (mpi.size() != 2)
            GTEST_SKIP() << "run this case through mpiexec -n 2";

        std::array<real_t, 3> values = rank_input(mpi.rank());
        opencal::communication::global_max_array(span<real_t>(values.data(), values.size()));

        EXPECT_EQ(values[0], real_t(2));
        EXPECT_EQ(values[1], real_t(10));
        EXPECT_EQ(values[2], real_t(7));
    }

    TEST(GlobalReduce, PackedSumIsIndependentOfValueCount)
    {
        const auto &mpi = ensure_mpi();
        if (mpi.size() != 2)
            GTEST_SKIP() << "run this case through mpiexec -n 2";

        // 上传数量从 1 到 6 各来一次：帧头是定长开销，任何「按 payload 长度切
        // 分字节流」的实现在某个长度上都会读偏，逐个长度覆盖才拦得住。
        for (std::size_t count = 1; count <= 6; ++count)
        {
            std::array<real_t, 6> values{};
            for (std::size_t i = 0; i < count; ++i)
                values[i] = static_cast<real_t>(mpi.rank() + 1) * static_cast<real_t>(i + 1);
            opencal::communication::global_sum_array(span<real_t>(values.data(), count));

            for (std::size_t i = 0; i < count; ++i)
            {
                EXPECT_EQ(values[i], real_t(3) * static_cast<real_t>(i + 1))
                    << "count=" << count << " element=" << i;
            }
        }
    }

#endif // OPENCAL_ENABLE_MPI

} // namespace
