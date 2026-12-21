#pragma once

#include <OpenCAL/observers/block_sampling.hpp>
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
        services_ = &args.services;
        if (moment_ == nullptr)
            targets_ = make_sample_targets(args.sim);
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
    /// PDF 路径按目标块序号从服务取当前步宏观场；力矩路径优先用原生量，
    /// 不经过它。
    const IObservationServices* services_ = nullptr;
    std::vector<SampleTarget> targets_;

    /// 单测要直接驱动取数与统计：configure 需要整套装配，而这里验证的是
    /// 「宏观场只经服务入口取」这条路径。
    friend class KineticEnergyTestAccess;
};

} // namespace opencal::observers

// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::KineticEnergy,
                              "KineticEnergy", kinetic_energy);
