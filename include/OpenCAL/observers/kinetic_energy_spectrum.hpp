#pragma once

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/observers/observer_base.hpp>

#include <fstream>

namespace opencal::pipeline {
struct ObserverFactoryArgs;
}

namespace opencal::observers {

/// Shell-averaged kinetic-energy spectrum.  Requires the moment capability.
class KineticEnergySpectrum final : public ObserverBase {
public:
    void configure_impl(const pipeline::ObserverFactoryArgs& args) override;
    void process(core::Index step, int /*parity*/) const override;

    bool supports(const IObservationServices& services) const override
    {
        return services.moment() != nullptr;
    }

private:
    const IObservationServices* services_ = nullptr;
    mutable std::ofstream out_;
};

} // namespace opencal::observers

OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver,
                          opencal::observers::KineticEnergySpectrum,
                          "KineticEnergySpectrum", kinetic_energy_spectrum);
