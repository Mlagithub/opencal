#include <OpenCAL/observers/kinetic_energy_spectrum.hpp>

#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/pipeline/observer_factory_args.hpp>

namespace opencal::observers {

void KineticEnergySpectrum::configure_impl(
    const pipeline::ObserverFactoryArgs& args)
{
    services_ = &args.services;

    out_.open(args.output_path);
    if (!out_.good())
        OPENCAL_WARN("KineticEnergySpectrum: cannot open '", args.output_path,
                     "'");
    else
        out_ << "Step,Shell,Energy\n";

    if (args.services.moment() == nullptr)
        OPENCAL_WARN("KineticEnergySpectrum requires the moment "
                     "representation; the observer will not produce data");
}

void KineticEnergySpectrum::process(core::Index step, int /*parity*/) const
{
    if (!out_.good() || services_ == nullptr)
        return;
    const IMomentServices* moment = services_->moment();
    if (moment == nullptr)
        return;
    moment->write_spectrum(out_, step);
}

} // namespace opencal::observers
