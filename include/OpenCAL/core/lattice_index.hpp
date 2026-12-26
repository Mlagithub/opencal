#pragma once
// 中性三维整数格点索引与半开盒，不携带坐标空间信息。

#include <OpenCAL/core/types.hpp>

#include <cstddef>
#include <type_traits>

namespace opencal::core
{
    struct LatticeIndex
    {
        int x = 0;
        int y = 0;
        int z = 0;

        friend constexpr bool operator==(const LatticeIndex &lhs, const LatticeIndex &rhs) noexcept
        {
            return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z;
        }

        friend constexpr bool operator!=(const LatticeIndex &lhs, const LatticeIndex &rhs) noexcept
        {
            return !(lhs == rhs);
        }
    };

    /// 半开区间盒 [lo, hi)，lo <= hi 为合法不变量。
    struct LatticeBox
    {
        LatticeIndex lo{};
        LatticeIndex hi{};

        constexpr bool empty() const noexcept
        {
            return hi.x <= lo.x || hi.y <= lo.y || hi.z <= lo.z;
        }

        constexpr bool contains(const LatticeIndex &cell) const noexcept
        {
            return cell.x >= lo.x && cell.x < hi.x && cell.y >= lo.y && cell.y < hi.y &&
                   cell.z >= lo.z && cell.z < hi.z;
        }

        constexpr std::size_t volume() const noexcept
        {
            if (empty())
                return 0;
            return static_cast<std::size_t>(hi.x - lo.x) * static_cast<std::size_t>(hi.y - lo.y) *
                   static_cast<std::size_t>(hi.z - lo.z);
        }

        friend constexpr bool operator==(const LatticeBox &lhs, const LatticeBox &rhs) noexcept
        {
            return lhs.lo == rhs.lo && lhs.hi == rhs.hi;
        }

        friend constexpr bool operator!=(const LatticeBox &lhs, const LatticeBox &rhs) noexcept
        {
            return !(lhs == rhs);
        }
    };

    /// 将平面下标拆成三维格点坐标；nx、ny 必须为正。
    OPENCAL_HOST_DEVICE constexpr LatticeIndex lattice_coords_from_flat(Index flat, int nx,
                                                                        int ny) noexcept
    {
        const Index plane = static_cast<Index>(nx) * static_cast<Index>(ny);
        return LatticeIndex{
            static_cast<int>(flat % static_cast<Index>(nx)),
            static_cast<int>((flat / static_cast<Index>(nx)) % static_cast<Index>(ny)),
            static_cast<int>(flat / plane)};
    }

    /// 将三维格点坐标压成平面下标；nx、ny 必须为正。
    OPENCAL_HOST_DEVICE constexpr Index lattice_flat_index(const LatticeIndex &cell, int nx,
                                                           int ny) noexcept
    {
        return static_cast<Index>(cell.z) * (static_cast<Index>(nx) * static_cast<Index>(ny)) +
               static_cast<Index>(cell.y) * static_cast<Index>(nx) + static_cast<Index>(cell.x);
    }

    /// 将坐标包裹进 [0, period)；period 非正时原样返回。
    OPENCAL_HOST_DEVICE constexpr int periodic_wrap(int coordinate, int period) noexcept
    {
        if (period <= 0)
            return coordinate;
        const int wrapped = coordinate % period;
        return wrapped < 0 ? wrapped + period : wrapped;
    }

    /// 在一个规则网格内求 `cell + step` 的扁平下标。周期轴越界时回绕，
    /// 非周期轴越界时返回 false。宿主边界算子与设备内核共用这一份映射规则。
    OPENCAL_HOST_DEVICE constexpr bool lattice_neighbor_index(const LatticeIndex &cell,
                                                              const LatticeIndex &step, int nx,
                                                              int ny, int nz, bool periodic_x,
                                                              bool periodic_y, bool periodic_z,
                                                              Index &flat_out) noexcept
    {
        int target_x = cell.x + step.x;
        if (periodic_x)
            target_x = periodic_wrap(target_x, nx);
        else if (target_x < 0 || target_x >= nx)
            return false;

        int target_y = cell.y + step.y;
        if (periodic_y)
            target_y = periodic_wrap(target_y, ny);
        else if (target_y < 0 || target_y >= ny)
            return false;

        int target_z = cell.z + step.z;
        if (periodic_z)
            target_z = periodic_wrap(target_z, nz);
        else if (target_z < 0 || target_z >= nz)
            return false;

        flat_out = lattice_flat_index(LatticeIndex{target_x, target_y, target_z}, nx, ny);
        return true;
    }

    static_assert(std::is_trivially_copyable_v<LatticeIndex>);
    static_assert(std::is_trivially_copyable_v<LatticeBox>);
} // namespace opencal::core
