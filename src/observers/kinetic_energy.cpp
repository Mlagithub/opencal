#include <OpenCAL/observers/kinetic_energy.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

std::vector<core::real_t> KineticEnergy::compute(core::Index /*step*/, int /*parity*/) const {
    core::real_t ek = 0.0;

    for (core::Index i = 0; i < macro_->num_nodes(); ++i) {
        core::real_t rho = macro_->rho(i);
        core::real_t ux = macro_->ux(i);
        core::real_t uy = macro_->uy(i);
        core::real_t uz = macro_->uz(i);

        ek += 0.5 * rho * (ux * ux + uy * uy + uz * uz);
    }

    ek = communication::global_sum(ek);
    return {ek};
}

} // namespace opencal::observers
