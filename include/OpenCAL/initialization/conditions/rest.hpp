#pragma once

#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/initialization/initial_condition.hpp>
#include <OpenCAL/initialization/initial_condition_registry.hpp>

namespace opencal::initialization
{

    /// Uniform rest state.  `Equilibrium` is registered as an alias.
    class Rest final : public IInitialCondition
    {
      public:
        std::string_view name() const override
        {
            return "Rest";
        }

        void apply(const InitContext &ctx, InitialFieldSet &f) const override
        {
            const auto rho = core::get_val_or<double>(ctx.params, "rho", core::RHO_0);
            const auto ux = core::get_val_or<double>(ctx.params, "ux", 0.0);
            const auto uy = core::get_val_or<double>(ctx.params, "uy", 0.0);
            const auto uz = core::get_val_or<double>(ctx.params, "uz", 0.0);

            for (core::Index i = 0; i < f.n; ++i)
            {
                if (ctx.mask && !(*ctx.mask)[i])
                    continue;
                f.rho[i] = static_cast<core::real_t>(rho);
                f.u[0][i] = static_cast<core::real_t>(ux);
                f.u[1][i] = static_cast<core::real_t>(uy);
                f.u[2][i] = static_cast<core::real_t>(uz);
                f.written[i] = 1;
            }
        }
    };

} // namespace opencal::initialization

OPENCAL_REGISTER_INITIAL_CONDITION(opencal::initialization::Rest, "Equilibrium", ic_equilibrium);
OPENCAL_REGISTER_INITIAL_CONDITION(opencal::initialization::Rest, "Rest", ic_rest);
