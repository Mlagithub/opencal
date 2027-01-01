// 编译期契约集中处：布局常量、对称索引与编解码类型特征在任何构建下都必须成立。
// 运行期只保留少量锚点断言，证明这些常量确实被生产模板使用，而不是只被编译器看到。

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/domain/field_storage.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>

namespace
{
    using opencal::representation::moment::MomentLayout;
    using opencal::domain::ValueCodec;

    static_assert(MomentLayout<2>::n_macro == 3);
    static_assert(MomentLayout<2>::n_pi == 3);
    static_assert(MomentLayout<3>::n_macro == 4);
    static_assert(MomentLayout<3>::n_pi == 6);

    // Two layers, one macro block and one symmetric Pi block per node.
    static_assert(2 * (MomentLayout<2>::n_macro + MomentLayout<2>::n_pi) == 12);
    static_assert(2 * (MomentLayout<3>::n_macro + MomentLayout<3>::n_pi) == 20);

    // D=2: xx, xy, yy
    static_assert(MomentLayout<2>::pi_index(0, 0) == 0);
    static_assert(MomentLayout<2>::pi_index(0, 1) == 1);
    static_assert(MomentLayout<2>::pi_index(1, 0) == 1);
    static_assert(MomentLayout<2>::pi_index(1, 1) == 2);

    // D=3: xx, xy, xz, yy, yz, zz
    static_assert(MomentLayout<3>::pi_index(0, 0) == 0);
    static_assert(MomentLayout<3>::pi_index(0, 1) == 1);
    static_assert(MomentLayout<3>::pi_index(0, 2) == 2);
    static_assert(MomentLayout<3>::pi_index(1, 0) == 1);
    static_assert(MomentLayout<3>::pi_index(1, 1) == 3);
    static_assert(MomentLayout<3>::pi_index(1, 2) == 4);
    static_assert(MomentLayout<3>::pi_index(2, 0) == 2);
    static_assert(MomentLayout<3>::pi_index(2, 1) == 4);
    static_assert(MomentLayout<3>::pi_index(2, 2) == 5);

    static_assert(std::is_same_v<opencal::core::real_t, opencal::core::compute_t>);
    static_assert(!ValueCodec<double>::quantized);
    static_assert(!ValueCodec<float>::quantized);
    static_assert(ValueCodec<std::int16_t>::quantized);
} // namespace

TEST(CompileTimeContracts, LayoutAndCodecTraits)
{
    // 运行期锚点：常量参与实际读写路径，而不是仅被 static_assert 引用。
    opencal::representation::moment::MomentStorage<3, float, float> storage(2);
    opencal::representation::moment::MomentView<3, float, float> view(storage.current());
    constexpr int xy = MomentLayout<3>::pi_index(0, 1);
    constexpr int yx = MomentLayout<3>::pi_index(1, 0);
    view.set_pi(1, 0, 1, 0.25f);
    EXPECT_FLOAT_EQ(view.pi(1, xy), 0.25f);
    EXPECT_FLOAT_EQ(view.pi(1, yx), 0.25f);
    EXPECT_EQ(static_cast<std::uint64_t>(MomentLayout<3>::pi_index(2, 2)), 5u);
}
