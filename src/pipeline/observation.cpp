#include <OpenCAL/pipeline/observation.hpp>

#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/force_coefficients.hpp>
#include <OpenCAL/observers/field_snapshot_observer.hpp>
#include <OpenCAL/observers/kinetic_energy_spectrum.hpp>
#include <OpenCAL/observers/momentum_exchange_force.hpp>
#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/observers/strouhal_number.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/observers/pdf_observation_services.hpp>

#include <cstddef>
#include <memory>

namespace opencal::pipeline {

namespace {

/// One `Execution.Observers` entry.  Observers read their own parameters from
/// `config`, so no per-observer mirror type is needed.
struct ObserverEntry {
    std::string type;
    cfg::View config{nullptr};
};

std::vector<ObserverEntry> parse_observers(cfg::View root)
{
    std::vector<ObserverEntry> entries;
    auto list = root.lookup("Execution.Observers");
    if (!list)
        return entries;
    auto array = list->array_view();
    if (!array)
        return entries;
    for (std::size_t i = 0; i < array->size(); ++i)
    {
        auto item = list->at(i);
        if (!item)
            continue;
        ObserverEntry entry;
        entry.type = core::get_val_or<std::string>(item.value(), "type",
                                                   std::string{});
        if (entry.type.empty())
            continue;
        entry.config = item.value();
        entries.push_back(std::move(entry));
    }
    return entries;
}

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
        if (!sim.blocks.empty() && !sim.blocks.front().distributions.empty())
            sim.observation_services =
                std::make_shared<observers::PdfObservationServices>(sim);
        else
            sim.observation_services =
                std::make_shared<observers::EmptyObservationServices>();
    }
    return *sim.observation_services;
}

} // namespace

void Observation::compile(
    const Config& config,
    cfg::View root,
    SimulationAssembly& sim,
    const preprocessing::PreprocessingResult& prep,
    const std::string& output_dir)
{
    using ObserverRegistry =
        core::Registry<std::string, std::unique_ptr<core::IObserver>>;

    auto& services = ensure_services(sim);

    static const domain::IndexLists kEmptyIndexLists;
    // 节点索引表只属于一个块；多块时各观测器按块自行遍历，这里不假定唯一块。
    const domain::IndexLists& idx_lists =
        (sim.blocks.size() == 1 && sim.blocks.front().index_lists)
            ? *sim.blocks.front().index_lists
            : kEmptyIndexLists;

    for (const auto& entry : parse_observers(root))
    {
        const core::Index interval = static_cast<core::Index>(
            core::get_val_or<int64_t>(entry.config, "interval", int64_t(100)));
        const std::string configured =
            core::get_val_or<std::string>(entry.config, "output_path",
                                         std::string{});
        const std::string out_path =
            resolve_output_path(output_dir, configured, entry.type);

        ObserverFactoryArgs fargs{entry.config, interval, out_path, output_dir,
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
             entry.type == "StrouhalNumber" ||
             entry.type == "MomentumExchangeForce" ||
             entry.type == "MomentumExchange"))
        {
            if (!sim.blocks.empty() && !sim.blocks.front().distributions.empty())
            {
                dispatch_by_lattice(
                    sim.blocks.front().distributions[0].lattice_tag, [&](auto lat) {
                        using L = typename decltype(lat)::type;
                        if (entry.type == "ForceCoefficients")
                            observer =
                                std::make_shared<observers::ForceCoefficients<L>>();
                        else if (entry.type == "StrouhalNumber")
                            observer =
                                std::make_shared<observers::StrouhalNumber<L>>();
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
            add(std::move(observer));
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
