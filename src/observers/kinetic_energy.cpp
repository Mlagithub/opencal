#include <OpenCAL/observers/kinetic_energy.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

std::vector<core::real_t> KineticEnergy::compute(core::Index /*step*/, int /*parity*/) const {
    // Prefer the representation-native quantity when it exists; otherwise
    // integrate the common macro view.
    if (moment_ != nullptr)
        return {static_cast<core::real_t>(moment_->kinetic_energy())};

    if (!macro_)
        return {core::real_t{0}};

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
