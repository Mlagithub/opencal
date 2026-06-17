#include <OpenCAL/observers/enstrophy.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

std::vector<core::real_t> Enstrophy::compute(core::Index /*step*/, int /*parity*/) const {
    core::Index Nx = macro_->nx(), Ny = macro_->ny();
    core::real_t ens = 0.0;
    for (core::Index y = 1; y < Ny - 1; ++y) {
        for (core::Index x = 1; x < Nx - 1; ++x) {
            core::Index ip = y * Nx + (x + 1);
            core::Index im = y * Nx + (x - 1);
            core::Index jp = (y + 1) * Nx + x;
            core::Index jm = (y - 1) * Nx + x;

            core::real_t dvdx = (macro_->uy(ip) - macro_->uy(im)) * 0.5;
            core::real_t dudy = (macro_->ux(jp) - macro_->ux(jm)) * 0.5;
            core::real_t w = dvdx - dudy;
            ens += 0.5 * w * w;
        }
    }
    ens = communication::global_sum(ens);
    return {ens};
}

} // namespace opencal::observers
