#pragma once

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/io/export_sink.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/observers/observer_base.hpp>

#include <string>

namespace opencal::pipeline {
struct ObserverFactoryArgs;
}

namespace opencal::observers {

/// Shell-averaged kinetic-energy spectrum.  Requires the moment capability.
///
/// 采样只把速度分量拷出来，FFT 与写盘交给后台队列的保序通道，因此同一个
/// 文件里的行仍按 step 递增。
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
    /// 追加行的交付入口：能谱追加按类别固定走保序通道。
    io::ExportSink sink_;
    /// 输出文件路径；打开失败时留空，process 直接跳过。
    std::string path_;
};

} // namespace opencal::observers

OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver,
                          opencal::observers::KineticEnergySpectrum,
                          "KineticEnergySpectrum", kinetic_energy_spectrum);
