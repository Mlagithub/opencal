#pragma once
// 全局域几何：唯一负责全局尺寸规范化、坐标/扁平下标互换与周期包裹。

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/types.hpp>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace opencal::domain
{
    class GridGeometry
    {
      public:
        explicit GridGeometry(const GridSpec &global_domain)
            : GridGeometry(global_domain.Nx, global_domain.Ny, global_domain.Nz,
                           global_domain.per_x, global_domain.per_y, global_domain.per_z)
        {
        }

        GridGeometry(core::Index nx, core::Index ny, core::Index nz = 1, bool per_x = false,
                     bool per_y = false, bool per_z = false)
        {
            const core::Index normalized_nz = nz == 0 ? core::Index(1) : nz;
            ASSERT_ENSURE(nx > 0 && ny > 0 && normalized_nz > 0, ConfigValidationFailed,
                          "GridGeometry",
                          "resolved grid dimensions must be positive (got " + std::to_string(nx) +
                              " x " + std::to_string(ny) + " x " + std::to_string(nz) + ")");
            ASSERT_ENSURE(nx <= kMaxGridExtent && ny <= kMaxGridExtent &&
                              normalized_nz <= kMaxGridExtent,
                          ConfigValidationFailed, "GridGeometry",
                          "resolved grid extent exceeds the supported per-axis maximum " +
                              std::to_string(kMaxGridExtent));

            constexpr core::Index kMaxIndex = std::numeric_limits<core::Index>::max();
            ASSERT_ENSURE(nx <= kMaxIndex / ny, ConfigValidationFailed, "GridGeometry",
                          "resolved grid node count overflows the storage index (Nx * Ny)");
            const core::Index xy = nx * ny;
            ASSERT_ENSURE(normalized_nz <= kMaxIndex / xy, ConfigValidationFailed, "GridGeometry",
                          "resolved grid node count overflows the storage index (Nx * Ny * Nz)");

            box_ = core::LatticeBox{core::LatticeIndex{0, 0, 0},
                                    core::LatticeIndex{static_cast<int>(nx), static_cast<int>(ny),
                                                       static_cast<int>(normalized_nz)}};
            periodic_mask_ = 0;
            if (per_x)
                periodic_mask_ = static_cast<std::uint8_t>(periodic_mask_ | 1u);
            if (per_y)
                periodic_mask_ = static_cast<std::uint8_t>(periodic_mask_ | 2u);
            if (per_z)
                periodic_mask_ = static_cast<std::uint8_t>(periodic_mask_ | 4u);
        }

        const core::LatticeBox &box() const noexcept
        {
            return box_;
        }
        const core::LatticeIndex &dims() const noexcept
        {
            return box_.hi;
        }

        core::Index num_nodes() const noexcept
        {
            return static_cast<core::Index>(box_.hi.x) * static_cast<core::Index>(box_.hi.y) *
                   static_cast<core::Index>(box_.hi.z);
        }

        bool periodic(int axis) const noexcept
        {
            if (axis < 0 || axis >= 3)
                return false;
            return (periodic_mask_ & static_cast<std::uint8_t>(1u << axis)) != 0;
        }

        core::LatticeIndex coords(core::Index flat_index) const noexcept
        {
            return core::lattice_coords_from_flat(flat_index, box_.hi.x, box_.hi.y);
        }

        core::Index flat_index(const core::LatticeIndex &cell) const noexcept
        {
            return core::lattice_flat_index(cell, box_.hi.x, box_.hi.y);
        }

        int wrap(int axis, int coordinate) const noexcept
        {
            if (!periodic(axis))
                return coordinate;
            int period = 0;
            if (axis == 0)
                period = box_.hi.x;
            else if (axis == 1)
                period = box_.hi.y;
            else
                period = box_.hi.z;
            return core::periodic_wrap(coordinate, period);
        }

        /// 求 `node_index` 沿 lattice 方向 `direction` 的邻居扁平下标：方向步长
        /// 只取自 lattice 速度表，周期轴越界回绕，非周期轴越界返回空。
        template <typename Lattice>
        std::optional<core::Index> neighbor_index(core::Index node_index, int direction) const
        {
            ASSERT_ENSURE(direction >= 0 && direction < Lattice::Q, ConfigValidationFailed,
                          "GridGeometry",
                          "direction " + std::to_string(direction) +
                              " is outside the lattice direction table [0, " +
                              std::to_string(Lattice::Q) + ")");
            const core::LatticeIndex step{Lattice::c[direction][0], Lattice::c[direction][1],
                                          Lattice::D > 2 ? Lattice::c[direction][2] : 0};
            core::Index neighbor = 0;
            if (!core::lattice_neighbor_index(coords(node_index), step, box_.hi.x, box_.hi.y,
                                              box_.hi.z, periodic(0), periodic(1), periodic(2),
                                              neighbor))
            {
                return std::nullopt;
            }
            return neighbor;
        }

        /// 求 `node_index` 沿 lattice 方向 `direction` 的邻居扁平下标，越界时
        /// 非周期轴夹到域端点（用于需要固定宽度差分模板的边界邻域近似）。
        template <typename Lattice>
        core::Index clamped_neighbor_index(core::Index node_index, int direction) const
        {
            ASSERT_ENSURE(direction >= 0 && direction < Lattice::Q, ConfigValidationFailed,
                          "GridGeometry",
                          "direction " + std::to_string(direction) +
                              " is outside the lattice direction table [0, " +
                              std::to_string(Lattice::Q) + ")");
            const core::LatticeIndex step{Lattice::c[direction][0], Lattice::c[direction][1],
                                          Lattice::D > 2 ? Lattice::c[direction][2] : 0};
            const core::LatticeIndex cell = coords(node_index);
            const int target[3] = {cell.x + step.x, cell.y + step.y, cell.z + step.z};
            const int extent[3] = {box_.hi.x, box_.hi.y, box_.hi.z};
            int clamped[3] = {0, 0, 0};
            for (int axis = 0; axis < 3; ++axis)
            {
                if (periodic(axis))
                    clamped[axis] = wrap(axis, target[axis]);
                else
                    clamped[axis] = std::clamp(target[axis], 0, extent[axis] - 1);
            }
            return flat_index(core::LatticeIndex{clamped[0], clamped[1], clamped[2]});
        }

        // ---- 自适应细化（AMR）预留接口 ----
        // 当前网格只有单一分辨率，层级比例固定为 1；下游需要父子坐标查询时
        // 统一走这些接口，不另行定义 Parent/Child 坐标类型。任何非 1:1 的
        // 比例都显式拒绝，避免与运行态等尺度语义静默不一致。

        static constexpr int refinement_ratio() noexcept
        {
            return 1;
        }

        static void require_supported_ratio(int ratio)
        {
            ASSERT_ENSURE(ratio == refinement_ratio(), ConfigValidationFailed, "GridGeometry",
                          "only uniform refinement ratio 1:1 is supported, got " +
                              std::to_string(ratio));
        }

        int parent_coordinate(int child_coordinate, int ratio = refinement_ratio()) const
        {
            require_supported_ratio(ratio);
            return child_coordinate / ratio;
        }

        std::pair<int, int> child_coordinate_range(int parent_coordinate_value,
                                                   int ratio = refinement_ratio()) const
        {
            require_supported_ratio(ratio);
            const int begin = parent_coordinate_value * ratio;
            return {begin, begin + ratio};
        }

        core::LatticeIndex parent_cell(const core::LatticeIndex &child_cell,
                                       int ratio = refinement_ratio()) const
        {
            require_supported_ratio(ratio);
            return core::LatticeIndex{child_cell.x / ratio, child_cell.y / ratio,
                                      child_cell.z / ratio};
        }

        core::LatticeBox child_cell_box(const core::LatticeIndex &parent_cell_value,
                                        int ratio = refinement_ratio()) const
        {
            require_supported_ratio(ratio);
            return core::LatticeBox{core::LatticeIndex{parent_cell_value.x * ratio,
                                                       parent_cell_value.y * ratio,
                                                       parent_cell_value.z * ratio},
                                    core::LatticeIndex{parent_cell_value.x * ratio + ratio,
                                                       parent_cell_value.y * ratio + ratio,
                                                       parent_cell_value.z * ratio + ratio}};
        }

      private:
        core::LatticeBox box_{};
        std::uint8_t periodic_mask_ = 0;
    };
} // namespace opencal::domain
