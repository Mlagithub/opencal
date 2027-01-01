#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/block_sampling.hpp>

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace opencal::test_support
{
    using core::Index;
    using core::real_t;

    /// Analytic macroscopic field over a nx*ny*nz grid, filled by a callback.
    struct TestField
    {
        std::vector<real_t> rho, ux, uy, uz;

        TestField(Index nx, Index ny, Index nz)
            : rho(nx * ny * nz, 1.0), ux(nx * ny * nz, 0.0), uy(nx * ny * nz, 0.0),
              uz(nx * ny * nz, 0.0)
        {
        }

        Index num_nodes() const
        {
            return rho.size();
        }
        static int num_components()
        {
            return 4;
        }

        const real_t *component_data(int c) const
        {
            switch (c)
            {
            case 0:
                return rho.data();
            case 1:
                return ux.data();
            case 2:
                return uy.data();
            default:
                return uz.data();
            }
        }

        static const char *component_name(int c)
        {
            static const char *names[] = {"rho", "ux", "uy", "uz"};
            return names[c];
        }

        static int num_vec_groups()
        {
            return 1;
        }

        opencal::domain::VecGroupInfo vec_group(int) const
        {
            return opencal::domain::VecGroupInfo{"Velocity", 1, 2, 3};
        }
    };

    inline opencal::domain::MacroFieldView view_of(TestField &field, Index nx, Index ny, Index nz)
    {
        return opencal::domain::MacroFieldView(opencal::domain::AnyFieldView(field), nx, ny, nz);
    }
} // namespace opencal::test_support

namespace opencal::test_support
{
    /// 无块几何的纯字段采样目标：按字段尺寸建几何、绑定宏观视图入口，
    /// 节点表取 SamplingView 对无块目标的默认展开（全节点）。
    template <typename Field>
    inline opencal::observers::SampleTarget make_macro_target(Field &field, Index nx, Index ny,
                                                              Index nz)
    {
        opencal::observers::SampleTarget target;
        target.grid_geometry = std::make_shared<opencal::domain::GridGeometry>(nx, ny, nz);
        target.macro = [&field, nx, ny, nz]() -> std::optional<opencal::domain::MacroFieldView>
        { return opencal::domain::MacroFieldView(opencal::domain::AnyFieldView(field), nx, ny, nz); };
        target.nodes = opencal::observers::SamplingView().collect_inner_nodes(target);
        return target;
    }
} // namespace opencal::test_support
