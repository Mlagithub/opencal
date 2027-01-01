#include <OpenCAL/observers/observer_base.hpp>

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/observers/observation_services.hpp>

namespace opencal::observers
{

    void ObserverBase::configure(const pipeline::ObserverFactoryArgs &args)
    {
        interval_ = args.interval;
        output_path_ = args.output_path;
        configure_impl(args);
    }

    bool ObserverBase::supports(const IObservationServices &services) const
    {
        return services.macro().has_value();
    }

} // namespace opencal::observers
