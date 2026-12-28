#pragma once
// ============================================================================
//  initial_condition.hpp — representation-neutral initial fields
// ============================================================================
//
//  Initial conditions only fill macroscopic quantities (rho, u).  A
//  representation-specific projector turns them into PDFs or moment state.
//  Keeping the macro state here lets the same condition serve both
//  representations and lets models own their default initial values.

#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/types.hpp>

#include <configweave/config.h>

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

namespace opencal::initialization
{

    struct InitContext
    {
        core::Index nx = 0, ny = 0, nz = 1;
        int dim = 2;
        /// Global origin of this rank in lattice units.  Serial runs use 0.
        double origin_x = 0.0, origin_y = 0.0, origin_z = 0.0;
        /// 整个域的格点数（不含 halo）。MPI 分解后 nx/ny/nz 只是本块，依赖域尺寸
        /// 的初始场（波长一类）必须用这里的值，否则各块取样到不同的场。
        core::Index domain_nx = 0, domain_ny = 0, domain_nz = 1;
        /// 1 = this node may be written by the condition; null means all.
        const std::vector<std::uint8_t> *mask = nullptr;
        /// The condition's own YAML sub-view.
        cfg::View params{nullptr};

        core::Index index(core::Index x, core::Index y, core::Index z = 0) const
        {
            return x + nx * (y + ny * z);
        }

        double gx(core::Index x) const
        {
            return origin_x + static_cast<double>(x);
        }
        double gy(core::Index y) const
        {
            return origin_y + static_cast<double>(y);
        }
        double gz(core::Index z) const
        {
            return origin_z + static_cast<double>(z);
        }
    };

    struct InitialFieldSet;

    class IInitialCondition
    {
      public:
        virtual ~IInitialCondition() = default;
        virtual std::string_view name() const = 0;
        virtual void apply(const InitContext &ctx, InitialFieldSet &fields) const = 0;
    };

    struct InitialFieldSet
    {
        core::Index n = 0;
        std::vector<core::real_t> rho;
        /// Velocity components: 0 = x, 1 = y, 2 = z.
        std::array<std::vector<core::real_t>, 3> u;
        /// 1 = this node is owned by the writer; the projector skips 0.
        std::vector<std::uint8_t> written;

        /// Reset to the uniform rest state.  `write_all` selects whether the
        /// default state or an explicit condition owns every node.
        void reset(core::Index nodes, std::uint8_t write_all = 1)
        {
            n = nodes;
            rho.assign(n, core::RHO_0);
            for (auto &component : u)
                component.assign(n, core::real_t(0));
            written.assign(n, write_all);
        }
    };

} // namespace opencal::initialization
