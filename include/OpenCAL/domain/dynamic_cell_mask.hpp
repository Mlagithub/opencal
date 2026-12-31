#pragma once
// ============================================================================
//  dynamic_cell_mask.hpp — lightweight per-cell mask for moving bodies / FSI
// ============================================================================
//
//  Separates dynamic solid/fluid topology from static BlockDomain extents so
//  moving bodies only update cells inside their swept AABB and immediately
//  report fresh fluid nodes (solid -> fluid) for refill.

#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/types.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace opencal::domain
{
    enum class DynamicCellState : std::uint8_t
    {
        Fluid = 0,
        Solid = 1,
        Interface = 2,
    };

    struct CellTransitionReport
    {
        std::vector<core::Index> solid_to_fluid; ///< Fresh fluid nodes needing refill.
        std::vector<core::Index> fluid_to_solid; ///< Newly covered solid nodes.
    };

    class DynamicCellMask
    {
      public:
        DynamicCellMask(core::Index nx, core::Index ny, core::Index nz = 1,
                        bool allocate_sdf = false)
            : nx_(nx), ny_(ny), nz_(nz > 0 ? nz : 1),
              states_(static_cast<std::size_t>(nx_ * ny_ * nz_),
                      static_cast<std::uint8_t>(DynamicCellState::Fluid))
        {
            if (allocate_sdf)
                sdf_.assign(states_.size(), core::real_t(1));
        }

        core::Index nx() const noexcept
        {
            return nx_;
        }
        core::Index ny() const noexcept
        {
            return ny_;
        }
        core::Index nz() const noexcept
        {
            return nz_;
        }
        core::Index num_nodes() const noexcept
        {
            return static_cast<core::Index>(states_.size());
        }
        bool has_sdf() const noexcept
        {
            return !sdf_.empty();
        }

        const std::uint8_t *data() const noexcept
        {
            return states_.data();
        }
        std::uint8_t *data() noexcept
        {
            return states_.data();
        }

        const core::real_t *sdf_data() const noexcept
        {
            return sdf_.empty() ? nullptr : sdf_.data();
        }

        DynamicCellState state(core::Index node) const noexcept
        {
            return static_cast<DynamicCellState>(states_[static_cast<std::size_t>(node)]);
        }

        core::real_t sdf(core::Index node) const noexcept
        {
            return sdf_.empty() ? core::real_t(0) : sdf_[static_cast<std::size_t>(node)];
        }

        /// Update only cells inside the clamped half-open AABB `box`.
        /// `signed_distance(x, y, z)` returns < 0 inside solid and >= 0 in fluid.
        template <typename SdfFn>
        CellTransitionReport update_aabb(const core::LatticeBox &box, SdfFn &&signed_distance)
        {
            CellTransitionReport report;
            const int x_lo = std::max(0, box.lo.x);
            const int y_lo = std::max(0, box.lo.y);
            const int z_lo = std::max(0, box.lo.z);
            const int x_hi = std::min(static_cast<int>(nx_), box.hi.x);
            const int y_hi = std::min(static_cast<int>(ny_), box.hi.y);
            const int z_hi = std::min(static_cast<int>(nz_), box.hi.z);

            for (int z = z_lo; z < z_hi; ++z)
            {
                for (int y = y_lo; y < y_hi; ++y)
                {
                    for (int x = x_lo; x < x_hi; ++x)
                    {
                        const core::Index node =
                            static_cast<core::Index>(x) +
                            nx_ * (static_cast<core::Index>(y) +
                                   ny_ * static_cast<core::Index>(z));
                        const auto prev =
                            static_cast<DynamicCellState>(states_[static_cast<std::size_t>(node)]);
                        const core::real_t phi = signed_distance(
                            static_cast<core::real_t>(x), static_cast<core::real_t>(y),
                            static_cast<core::real_t>(z));
                        if (!sdf_.empty())
                            sdf_[static_cast<std::size_t>(node)] = phi;

                        const DynamicCellState next = (phi < core::real_t(0))
                                                          ? DynamicCellState::Solid
                                                          : DynamicCellState::Fluid;
                        states_[static_cast<std::size_t>(node)] =
                            static_cast<std::uint8_t>(next);

                        if (prev == DynamicCellState::Solid && next == DynamicCellState::Fluid)
                            report.solid_to_fluid.push_back(node);
                        else if (prev == DynamicCellState::Fluid && next == DynamicCellState::Solid)
                            report.fluid_to_solid.push_back(node);
                    }
                }
            }
            return report;
        }

      private:
        core::Index nx_ = 0;
        core::Index ny_ = 0;
        core::Index nz_ = 1;
        std::vector<std::uint8_t> states_;
        std::vector<core::real_t> sdf_;
    };

} // namespace opencal::domain
