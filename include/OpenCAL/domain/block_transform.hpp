#pragma once
// 传给 CPU/GPU 内核的 POD 块几何描述：原点、halo 厚度、局部尺寸、全局尺寸与周期掩码。

#include <OpenCAL/core/lattice/lattice_macros.hpp>

#include <cstdint>
#include <type_traits>

namespace opencal::domain
{
    /// 与具体网格对象解耦的扁平几何参数，供设备内核与宿主内核共享同一映射语义。
    /// 每个块各自持有自己的变换并作为内核值参数传入，同 rank 可以同时容纳
    /// 不同尺寸的块，不依赖任何进程级共享偏移表。
    ///
    /// 局部内存坐标 `(mx,my,mz)` 对应的全局格点坐标为
    /// `origin + local - halo`，周期轴按全局尺寸回绕；`periodic_mask` 描述全局
    /// 周期语义。局部内存只有在没有 halo 且局部尺寸等于全局尺寸时才可以就地
    /// 回绕，否则跨块周期由 halo 交换提供，块边界外视为不可用。
    struct BlockTransform
    {
        int origin_x = 0;
        int origin_y = 0;
        int origin_z = 0;
        int halo_x = 0;
        int halo_y = 0;
        int halo_z = 0;
        int nx = 0;
        int ny = 0;
        int nz = 0;
        int global_nx = 0;
        int global_ny = 0;
        int global_nz = 0;
        std::uint8_t periodic_mask = 0;

        OPENCAL_HOST_DEV constexpr bool periodic(int axis) const noexcept
        {
            return (periodic_mask & static_cast<std::uint8_t>(1u << axis)) != 0;
        }

        OPENCAL_HOST_DEV constexpr int extent(int axis) const noexcept
        {
            return axis == 0 ? nx : (axis == 1 ? ny : nz);
        }

        OPENCAL_HOST_DEV constexpr int halo(int axis) const noexcept
        {
            return axis == 0 ? halo_x : (axis == 1 ? halo_y : halo_z);
        }

        OPENCAL_HOST_DEV constexpr int global_extent(int axis) const noexcept
        {
            return axis == 0 ? global_nx : (axis == 1 ? global_ny : global_nz);
        }

        /// 局部内存边界能否直接按局部尺寸回绕。只有全局周期且该轴没有 halo、
        /// 局部尺寸等于全局尺寸时才成立；含 halo 的分解轴由 halo 交换跨块数据。
        OPENCAL_HOST_DEV constexpr bool wraps_within_block(int axis) const noexcept
        {
            return periodic(axis) && halo(axis) == 0 && extent(axis) == global_extent(axis);
        }
    };

    static_assert(std::is_trivially_copyable_v<BlockTransform>);
} // namespace opencal::domain
