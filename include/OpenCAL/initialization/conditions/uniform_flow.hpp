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
    std::string_view name() const override { return "UniformFlow"; }

    void apply(const InitContext &ctx, InitialFieldSet &f) const override
    {
        const auto v = core::get_vec_or<core::real_t, 3>(
            ctx.params, "velocity", {});
        const double amp =
            core::get_val_or<double>(ctx.params, "perturbation_amplitude", 0.0);
        const double k =
            core::get_val_or<double>(ctx.params, "perturbation_wavenumber", 0.0);
        const double rho = core::get_val_or<double>(ctx.params, "rho", core::RHO_0);

        for (core::Index z = 0; z < ctx.nz; ++z)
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
                    f.u[1][i] = static_cast<core::real_t>(v[1] + dy);
                    f.u[2][i] = v[2];
                    f.written[i] = 1;
                }
            }
    }
};

} // namespace opencal::initialization

OPENCAL_REGISTER_INITIAL_CONDITION(opencal::initialization::UniformFlow,
                                   "UniformFlow", ic_uniform_flow);
