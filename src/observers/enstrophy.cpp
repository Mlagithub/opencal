#include <OpenCAL/observers/enstrophy.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

std::vector<core::real_t> Enstrophy::compute(core::Index /*step*/, int /*parity*/) const {
    refresh_macro_view(services_, macro_);
    return {enstrophy_of(*macro_)};
}

core::real_t enstrophy_of(const domain::MacroFieldView& macro) {
    const core::Index nx = macro.nx();
    const core::Index ny = macro.ny();
    const core::Index nz = macro.nz();
    const auto at = [nx, ny](core::Index x, core::Index y, core::Index z) {
        return x + nx * (y + ny * z);
    };

    // A single layer means the flow has no z dependence: the z derivatives are
    // zero rather than taken against a ghost layer.
    const bool two_d = nz == 1;
    const core::Index z_begin = two_d ? 0 : 1;
    const core::Index z_end = two_d ? 0 : nz - 2;

    core::real_t ens = 0.0;
    for (core::Index z = z_begin; z <= z_end; ++z) {
        for (core::Index y = 1; y + 1 < ny; ++y) {
            for (core::Index x = 1; x + 1 < nx; ++x) {
                const core::real_t dux_dy =
                    0.5 * (macro.ux(at(x, y + 1, z)) - macro.ux(at(x, y - 1, z)));
                const core::real_t duy_dx =
                    0.5 * (macro.uy(at(x + 1, y, z)) - macro.uy(at(x - 1, y, z)));

                core::real_t wx = 0.0, wy = 0.0;
                const core::real_t wz = duy_dx - dux_dy;
                if (!two_d) {
                    const core::real_t dux_dz =
                        0.5 * (macro.ux(at(x, y, z + 1)) - macro.ux(at(x, y, z - 1)));
                    const core::real_t duy_dz =
                        0.5 * (macro.uy(at(x, y, z + 1)) - macro.uy(at(x, y, z - 1)));
                    const core::real_t duz_dx =
                        0.5 * (macro.uz(at(x + 1, y, z)) - macro.uz(at(x - 1, y, z)));
                    const core::real_t duz_dy =
                        0.5 * (macro.uz(at(x, y + 1, z)) - macro.uz(at(x, y - 1, z)));
                    wx = duz_dy - duy_dz;
                    wy = dux_dz - duz_dx;
                }
                ens += 0.5 * (wx * wx + wy * wy + wz * wz);
            }
        }
    }
    return communication::global_sum(ens);
}

} // namespace opencal::observers
