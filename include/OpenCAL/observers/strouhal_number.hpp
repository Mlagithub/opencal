#pragma once

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/force_coefficients.hpp>

#include <paramweave/parameter.h>

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace opencal::observers
{

    /**
     * @brief 由升力系数的时间序列估计斯特劳哈尔数。
     *
     * 升力直接由壁面力采样得到（与 ForceCoefficients 同一份数据），再在采样序列
     * 上做过零检测求周期；样本在 compute() 里自动追加，所以输出的 St 与同一时刻
     * 的 Cl 序列始终同源。
     *
     * 过零点在 step 坐标上插值，所以周期单位就是格子步，跟观测间隔无关。
     *
     * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
     */
    template <typename Lattice> class StrouhalNumber : public CsvTimeSeriesObserver
    {
      public:
        StrouhalNumber() = default;

        void configure_impl(const pipeline::ObserverFactoryArgs &args) override
        {
            configure_csv(std::string(args.output_path), args.interval, {"StrouhalNumber"});
            ref_len_ = static_cast<core::real_t>(
                paramweave::get_or_default<paramweave::ExecutionObserversAnyRefLengthKey>(
                    args.config));
            ref_vel_ = static_cast<core::real_t>(
                paramweave::get_or_default<paramweave::ExecutionObserversAnyRefVelKey>(
                    args.config));
            window_size_ = static_cast<core::Index>(
                paramweave::get_or_default<paramweave::ExecutionObserversAnyWindowSizeKey>(
                    args.config));
            sampler_.configure(args);
        }

        bool supports(const observers::IObservationServices &services) const override
        {
            return services.moment() != nullptr || services.macro().has_value();
        }

        /// 追加一个升力样本。
        void push_cl(core::Index step, core::real_t cl) const
        {
            samples_.push_back({step, cl});
            while (samples_.size() > static_cast<std::size_t>(window_size_))
                samples_.erase(samples_.begin());
        }

        /// 用一条 (step, Cl) 序列估计 St；单独暴露出来便于单测。
        static core::real_t estimate(
            const std::vector<std::pair<core::Index, core::real_t>> &samples, core::real_t ref_len,
            core::real_t ref_vel)
        {
            if (samples.size() < 4)
                return 0.0;

            std::vector<core::real_t> crossings;
            for (std::size_t i = 1; i < samples.size(); ++i)
            {
                const core::real_t a = samples[i - 1].second;
                const core::real_t b = samples[i].second;
                if (a * b < 0.0)
                {
                    // 线性插值过零时刻（单位：格子步）
                    const core::real_t frac = std::abs(a) / (std::abs(a) + std::abs(b));
                    const auto span =
                        static_cast<core::real_t>(samples[i].first - samples[i - 1].first);
                    crossings.push_back(static_cast<core::real_t>(samples[i - 1].first) +
                                        frac * span);
                }
            }
            if (crossings.size() < 2)
                return 0.0;

            // 相邻过零点相差半个周期
            core::real_t sum = 0.0;
            for (std::size_t i = 1; i < crossings.size(); ++i)
                sum += crossings[i] - crossings[i - 1];
            const core::real_t period = 2.0 * sum / static_cast<core::real_t>(crossings.size() - 1);
            if (period <= 0.0 || ref_vel == 0.0)
                return 0.0;
            return ref_len / (ref_vel * period);
        }

      protected:
        std::vector<core::real_t> compute(core::Index step, int parity) const override
        {
            if (!sampler_.available())
                return {0.0};

            const auto sample = sampler_.sample(parity);
            const auto &flow_dir = sampler_.flow_dir();
            // 与 ForceCoefficients 同一个升力定义：面内、垂直于来流，带符号
            core::real_t lift = 0;
            if constexpr (Lattice::D >= 2)
                lift = sample.total[0] * (-flow_dir[1]) + sample.total[1] * flow_dir[0];

            push_cl(step, lift);
            return {estimate(samples_, ref_len_, ref_vel_)};
        }

      private:
        WallForceSampler<Lattice> sampler_;
        core::real_t ref_len_ = 1.0;
        core::real_t ref_vel_ = 1.0;
        core::Index window_size_ = 500;
        /// 采样序列：过零检测需要绝对步数才能给出以步为单位的周期。
        mutable std::vector<std::pair<core::Index, core::real_t>> samples_;
    };

} // namespace opencal::observers
