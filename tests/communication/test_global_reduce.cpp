// ============================================================================
//  test_global_reduce.cpp — 数组归约原语的单 rank 等价性
// ============================================================================
//
//  观测采样把同一算子的多个量打包成一次 Allreduce；打包本身不能改变数值。
//  没有其他 rank 时归约必须是恒等映射，这里固定住这个契约。

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

#include <gtest/gtest.h>

#include <array>

namespace {

using opencal::core::real_t;
using opencal::core::span;

TEST(GlobalReduce, SumArrayKeepsEveryElementWithoutOtherRanks) {
    std::array<real_t, 3> values{real_t(1), real_t(-2), real_t(0.5)};
    opencal::communication::global_sum_array(
        span<real_t>(values.data(), values.size()));

    EXPECT_EQ(values[0], real_t(1));
    EXPECT_EQ(values[1], real_t(-2));
    EXPECT_EQ(values[2], real_t(0.5));
}

TEST(GlobalReduce, MaxArrayKeepsEveryElementWithoutOtherRanks) {
    std::array<real_t, 2> values{real_t(-1), real_t(3)};
    opencal::communication::global_max_array(
        span<real_t>(values.data(), values.size()));

    EXPECT_EQ(values[0], real_t(-1));
    EXPECT_EQ(values[1], real_t(3));
}

TEST(GlobalReduce, EmptyArrayIsAccepted) {
    std::array<real_t, 1> values{real_t(7)};
    opencal::communication::global_sum_array(span<real_t>(values.data(), 0));
    opencal::communication::global_max_array(span<real_t>(values.data(), 0));

    EXPECT_EQ(values[0], real_t(7));
}

TEST(GlobalReduce, VectorSumGoesThroughThePackedPath) {
    const opencal::core::Vector<real_t, 3> local{real_t(1), real_t(2), real_t(3)};
    const auto global = opencal::communication::global_sum_vec(local);

    EXPECT_EQ(global[0], local[0]);
    EXPECT_EQ(global[1], local[1]);
    EXPECT_EQ(global[2], local[2]);
}

} // namespace
