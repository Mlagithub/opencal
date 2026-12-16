#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/registry.hpp>
#include <optional>
#include <vector>
#include <string>

namespace opencal::observers {

/**
 * @brief Monitors total kinetic energy E_k = 1/2 * integral(rho * |u|^2) dV.
 *
 * Output CSV columns: Step, KineticEnergy
 */
class KineticEnergy : public CsvTimeSeriesObserver {
public:
    KineticEnergy() = default;

    void configure_impl(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval,
                      {"KineticEnergy"});
        moment_ = args.services.moment();
        if (moment_ == nullptr && !args.sim.block().distributions.empty())
            macro_ = args.sim.block().distributions[0].macro_field();
    }

    bool supports(const IObservationServices& services) const override
    {
        return services.moment() != nullptr || services.macro().has_value();
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    /// Native moment capability, preferred when available.
    const IMomentServices* moment_ = nullptr;
    std::optional<domain::MacroFieldView> macro_;
};

} // namespace opencal::observers

// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::KineticEnergy,
                              "KineticEnergy", kinetic_energy);
