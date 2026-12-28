#pragma once

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/io/export_sink.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/observers/observer_base.hpp>

#include <string>

namespace opencal::pipeline
{
    struct ObserverFactoryArgs;
}

namespace opencal::observers
{

    /// Shell-averaged kinetic-energy spectrum.  Requires the moment capability.
    ///
    /// 采样只把速度分量拷出来，FFT 与写盘交给后台队列的保序通道，因此同一个
    /// 文件里的行仍按 step 递增。
    class KineticEnergySpectrum final : public ObserverBase
    {
      public:
        void configure_impl(const pipeline::ObserverFactoryArgs &args) override;
        void process(core::Index step, int /*parity*/) const override;
        void finalize() override;

        bool supports(const IObservationServices &services) const override
        {
            return services.moment() != nullptr;
        }

      private:
        const IObservationServices *services_ = nullptr;
        /// 追加行的交付入口：能谱追加按类别固定走保序通道。
        io::ExportSink sink_;
        /// 输出文件路径。
        std::string path_;
        /// 只有 rank 0 打开并追加同一个 CSV，其他 rank 仍参与 staging 的全局
        /// 归约但不碰文件，避免多 rank 同时截断/追加同一路径造成交错或覆盖。
        bool writer_ = true;
        /// rank 0 在 configure 阶段打开文件失败。configure 直接终止会让其余
        /// rank 在进入集合归约时等不到它，所以失败推迟到 process：先参与归约，
        /// 再发布一个必然失败的追加产物，按 Fatal 语义让运行失败。
        bool open_failed_ = false;
        /// 打开失败已经通过 process 或 finalize 发布过；两者都只上报一次。
        mutable bool failure_reported_ = false;
        /// 最近一次 process 的步号；从未采样时保持 0，供 finalize 上报配置期失败。
        mutable core::Index last_step_ = 0;
    };

} // namespace opencal::observers

OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::KineticEnergySpectrum,
                          "KineticEnergySpectrum", kinetic_energy_spectrum);
