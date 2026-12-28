#pragma once

#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/initialization/initial_condition.hpp>
#include <OpenCAL/initialization/initial_condition_registry.hpp>

#include <cmath>

namespace opencal::initialization
{

    class UniformFlow final : public IInitialCondition
    {
      public:
        std::string_view name() const override
        {
            return "UniformFlow";
        }

        void apply(const InitContext &ctx, InitialFieldSet &f) const override
        {
            const auto v = core::get_vec_or<core::real_t, 3>(ctx.params, "velocity", {});
            const double amp = core::get_val_or<double>(ctx.params, "perturbation_amplitude", 0.0);
            const double k = core::get_val_or<double>(ctx.params, "perturbation_wavenumber", 0.0);
            // 展向扰动：上面的 sin(k*gy(y)) 只依赖 y，三维算例里它是严格展向不变
            // 的（z 方向被周期化后 z 不变解仍是精确解），三维失稳只能从舍入误差
            // 长起来，Re=3900 的算例实测要 2–4 万步才到 O(1)。给一个单位量级
            // 的展向正弦种子能把这段等待省掉。默认 0，二维算例行为完全不变。
            const double amp_z =
                core::get_val_or<double>(ctx.params, "perturbation_amplitude_z", 0.0);
            const double kz =
                core::get_val_or<double>(ctx.params, "perturbation_wavenumber_z", 0.0);
            const double rho = core::get_val_or<double>(ctx.params, "rho", core::RHO_0);

            for (core::Index z = 0; z < ctx.nz; ++z)
            {
                // 横向速度的展向调制 → 直接给出流向涡量（∂u_y/∂z ≠ 0）。
                const double dz = amp_z * std::sin(kz * ctx.gz(z));
                for (core::Index y = 0; y < ctx.ny; ++y)
                {
                    const double dy = amp * std::sin(k * ctx.gy(y));
                    for (core::Index x = 0; x < ctx.nx; ++x)
                    {
                        const core::Index i = ctx.index(x, y, z);
                        if (ctx.mask && !(*ctx.mask)[i])
                            continue;
                        f.rho[i] = static_cast<core::real_t>(rho);
                        f.u[0][i] = v[0];
                        f.u[1][i] = static_cast<core::real_t>(v[1] + dy + dz);
                        f.u[2][i] = static_cast<core::real_t>(v[2] + 0.5 * dz);
                        f.written[i] = 1;
                    }
                }
            }
        }
    };

} // namespace opencal::initialization

OPENCAL_REGISTER_INITIAL_CONDITION(opencal::initialization::UniformFlow, "UniformFlow",
                                   ic_uniform_flow);
