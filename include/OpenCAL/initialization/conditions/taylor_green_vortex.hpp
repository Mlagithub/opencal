#pragma once

#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/initialization/initial_condition.hpp>
#include <OpenCAL/initialization/initial_condition_registry.hpp>

#include <paramweave/parameter.h>

#include <cmath>

namespace opencal::initialization
{

    class TaylorGreenVortex final : public IInitialCondition
    {
      public:
        std::string_view name() const override
        {
            return "TaylorGreenVortex";
        }

        void apply(const InitContext &ctx, InitialFieldSet &f) const override
        {
            constexpr double kPi = 3.14159265358979323846;
            const double u0 =
                paramweave::get_or_default<paramweave::InitialconditionU0Key>(ctx.params);
            // 波长按整个域算：MPI 下每块只拿到一部分格点，用本块尺寸会让各块
            // 取样到不同波长的场。
            const auto dn_x = ctx.domain_nx > 0 ? ctx.domain_nx : ctx.nx;
            const auto dn_y = ctx.domain_ny > 0 ? ctx.domain_ny : ctx.ny;
            const auto dn_z = ctx.domain_nz > 0 ? ctx.domain_nz : ctx.nz;
            const double kx = 2.0 * kPi / static_cast<double>(dn_x);
            const double ky = 2.0 * kPi / static_cast<double>(dn_y);
            const double kz = 2.0 * kPi / static_cast<double>(dn_z);

            for (core::Index z = 0; z < ctx.nz; ++z)
                for (core::Index y = 0; y < ctx.ny; ++y)
                    for (core::Index x = 0; x < ctx.nx; ++x)
                    {
                        const core::Index i = ctx.index(x, y, z);
                        if (ctx.mask && !(*ctx.mask)[i])
                            continue;

                        const double xc = ctx.gx(x) + 0.5;
                        const double yc = ctx.gy(y) + 0.5;
                        const double zc = ctx.gz(z) + 0.5;

                        f.rho[i] = core::RHO_0;
                        if (ctx.dim == 2)
                        {
                            f.u[0][i] = static_cast<core::real_t>(u0 * std::sin(kx * xc) *
                                                                  std::cos(ky * yc));
                            f.u[1][i] = static_cast<core::real_t>(-u0 * std::cos(kx * xc) *
                                                                  std::sin(ky * yc));
                            f.u[2][i] = core::real_t(0);
                        }
                        else
                        {
                            const double sx = std::sin(kx * xc), cx = std::cos(kx * xc);
                            const double sy = std::sin(ky * yc), cy = std::cos(ky * yc);
                            const double sz = std::sin(kz * zc), cz = std::cos(kz * zc);
                            f.u[0][i] = static_cast<core::real_t>(u0 * cx * sy * sz);
                            f.u[1][i] = static_cast<core::real_t>(-0.5 * u0 * sx * cy * sz);
                            f.u[2][i] = static_cast<core::real_t>(-0.5 * u0 * sx * sy * cz);
                        }
                        f.written[i] = 1;
                    }
        }
    };

} // namespace opencal::initialization

OPENCAL_REGISTER_INITIAL_CONDITION(opencal::initialization::TaylorGreenVortex, "TaylorGreenVortex",
                                   ic_taylor_green_vortex);
