#include "observer_compiler.hpp"

#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/force_coefficients.hpp>
#include <OpenCAL/observers/kinetic_energy_spectrum.hpp>
#include <OpenCAL/observers/momentum_exchange_force.hpp>
#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/observers/pdf_observation_services.hpp>
#include <OpenCAL/pipeline/observer_factory_args.hpp>
#include <OpenCAL/pipeline/observation_plan.hpp>
#include <OpenCAL/pipeline/pdf_scheme_access.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <memory>

namespace opencal::pipeline {

namespace {

std::string resolve_output_path(const std::string& output_dir,
                                const std::string& configured,
                                const std::string& type)
{
    const std::string name = configured.empty() ? type + ".csv" : configured;
    if (output_dir.empty())
        return name;
    const bool absolute =
        (!name.empty() && (name.front() == '/' || name.front() == '\\')) ||
        (name.size() > 1 && name[1] == ':');
    return absolute ? name : output_dir + "/" + name;
}

observers::IObservationServices& ensure_services(SimulationAssembly& sim)
{
    if (!sim.observation_services)
    {
        if (!sim.distributions.empty())
            sim.observation_services =
                std::make_shared<observers::PdfObservationServices>(sim);
        else
            sim.observation_services =
                std::make_shared<observers::EmptyObservationServices>();
    }
    return *sim.observation_services;
}

} // namespace

void compile_configured_observers(
    const Config& config,
    cfg::View root,
    SimulationAssembly& sim,
    const preprocessing::PreprocessingResult& prep,
    const std::string& output_dir,
    ObservationPlan& observations)
{
    using ObserverRegistry =
        core::Registry<std::string, std::unique_ptr<core::IObserver>>;

    auto& services = ensure_services(sim);

    static const domain::IndexLists kEmptyIndexLists;
    const domain::IndexLists& idx_lists =
        sim.index_lists ? *sim.index_lists : kEmptyIndexLists;

    for (const auto& entry : parse_observers(root))
    {
        const core::Index interval = static_cast<core::Index>(
            core::get_val_or<int64_t>(entry.config, "interval", int64_t(100)));
        const std::string configured =
            core::get_val_or<std::string>(entry.config, "output_path",
                                         std::string{});
        const std::string out_path =
            resolve_output_path(output_dir, configured, entry.type);

        ObserverFactoryArgs fargs{entry.config, interval, out_path,
                                  sim, config, prep, idx_lists,
                                  *sim.driver, services};

        std::shared_ptr<core::IObserver> observer;
        if (auto uniq = ObserverRegistry::instance().try_create(entry.type))
        {
            auto* base =
                dynamic_cast<observers::ObserverBase*>(uniq.get());
            if (base != nullptr && !base->supports(services))
            {
                OPENCAL_WARN("Observer '", entry.type,
                             "' requires capabilities this representation does "
                             "not provide; it will NOT run.");
                continue;
            }
            uniq->configure(fargs);
            observer = std::shared_ptr<core::IObserver>(std::move(uniq));
        }

        // PDF-only fallback for lattice-templated observers.  The template
        // dispatch stays here; builders never branch on observer types.
        if (!observer &&
            (entry.type == "ForceCoefficients" ||
             entry.type == "MomentumExchangeForce" ||
             entry.type == "MomentumExchange"))
        {
            if (!sim.distributions.empty())
            {
                dispatch_by_lattice(
                    sim.distributions[0].lattice_tag, [&](auto lat) {
                        using L = typename decltype(lat)::type;
                        if (entry.type == "ForceCoefficients")
                            observer =
                                std::make_shared<observers::ForceCoefficients<L>>();
                        else
                            observer = std::make_shared<
                                observers::MomentumExchangeForce<L>>();
                        observer->configure(fargs);
                    });
            }
        }

        if (observer)
        {
            OPENCAL_DEBUG("Observer '", entry.type,
                          "' registered at interval=", interval);
            observations.add(std::move(observer), interval);
        }
        else
        {
            OPENCAL_WARN("Observer type '", entry.type,
                         "' is not available for this representation; "
                         "it will NOT run.");
        }
    }
}

} // namespace opencal::pipeline
