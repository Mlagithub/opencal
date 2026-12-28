#pragma once

#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/initialization/initial_condition.hpp>
#include <OpenCAL/initialization/initial_condition_registry.hpp>

#include <paramweave/parameter.h>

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
            const auto v = core::Vector<core::real_t, 3>::from_config(
                paramweave::get_or_default<paramweave::InitialconditionVelocityKey>(ctx.params));
            const double amp =
                paramweave::get_or_default<paramweave::InitialconditionPerturbationAmplitudeKey>(
                    ctx.params);
            const double k =
                paramweave::get_or_default<paramweave::InitialconditionPerturbationWavenumberKey>(
                    ctx.params);
            // 展向扰动：上面的 sin(k*gy(y)) 只依赖 y，三维算例里它是严格展向不变
            // 的（z 方向被周期化后 z 不变解仍是精确解），三维失稳只能从舍入误差
            // 长起来，Re=3900 的算例实测要 2–4 万步才到 O(1)。给一个单位量级
            // 的展向正弦种子能把这段等待省掉。默认 0，二维算例行为完全不变。
            const double amp_z =
                paramweave::get_or_default<paramweave::InitialconditionPerturbationAmplitudeZKey>(
                    ctx.params);
            const double kz =
                paramweave::get_or_default<paramweave::InitialconditionPerturbationWavenumberZKey>(
                    ctx.params);
            const double rho =
                paramweave::get_or_default<paramweave::InitialconditionRhoKey>(ctx.params);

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
