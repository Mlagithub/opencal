#pragma once

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/observation_services.hpp>

#include <optional>
#include <string>
#include <vector>

namespace opencal::observers
{

    /**
     * @brief Monitors total kinetic energy E_k = 1/2 * integral(rho * |u|^2) dV.
     *
     * Output CSV columns: Step, KineticEnergy
     */
    class KineticEnergy : public CsvTimeSeriesObserver
    {
      public:
        KineticEnergy() = default;

        void configure_impl(const pipeline::ObserverFactoryArgs &args) override
        {
            configure_csv(std::string(args.output_path), args.interval, {"KineticEnergy"});
            moment_ = args.services.moment();
            targets_ = make_sample_targets(args.sim, args.services);
        }

        bool supports(const IObservationServices &services) const override
        {
            return services.moment() != nullptr || services.macro().has_value();
        }

        core::SamplingRequest sampling_request() const override
        {
            return core::SamplingRequest{core::SamplingKind::GlobalReduction, {}, 0, 0, 0, 0};
        }

        /// 程序化配置：直接注入采样目标与可选的原生力矩服务。
        void configure_direct(std::vector<SampleTarget> targets,
                              const IMomentServices *moment = nullptr);

      protected:
        std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

      private:
        /// Native moment capability, preferred when available.
        const IMomentServices *moment_ = nullptr;
        /// PDF 路径按目标绑定的入口取当前步宏观场；力矩路径优先用原生量，
        /// 不经过它。
        std::vector<SampleTarget> targets_;
    };

} // namespace opencal::observers

// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::KineticEnergy,
                          "KineticEnergy", kinetic_energy);
