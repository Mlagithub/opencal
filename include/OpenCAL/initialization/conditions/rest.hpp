#pragma once

#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/initialization/initial_condition.hpp>
#include <OpenCAL/initialization/initial_condition_registry.hpp>

#include <paramweave/parameter.h>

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
            const auto rho =
                paramweave::get_or_default<paramweave::InitialconditionRhoKey>(ctx.params);
            const auto ux =
                paramweave::get_or_default<paramweave::InitialconditionUxKey>(ctx.params);
            const auto uy =
                paramweave::get_or_default<paramweave::InitialconditionUyKey>(ctx.params);
            const auto uz =
                paramweave::get_or_default<paramweave::InitialconditionUzKey>(ctx.params);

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
