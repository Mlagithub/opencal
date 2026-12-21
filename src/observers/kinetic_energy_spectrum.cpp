#include <OpenCAL/observers/kinetic_energy_spectrum.hpp>

#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/sampling.hpp>
#include <OpenCAL/pipeline/observation.hpp>

#include <fstream>
#include <memory>
#include <stdexcept>
#include <utility>

namespace opencal::observers {

void KineticEnergySpectrum::configure_impl(
    const pipeline::ObserverFactoryArgs& args)
{
    services_ = &args.services;
    sink_ = args.sim.export_sink();
    path_ = args.output_path;

    std::ofstream out(path_);
    if (!out.good())
    {
        OPENCAL_WARN("KineticEnergySpectrum: cannot open '", path_, "'");
        path_.clear();
    }
    else
    {
        out << "Step,Shell,Energy\n";
    }

    if (args.services.moment() == nullptr)
        OPENCAL_WARN("KineticEnergySpectrum requires the moment "
                     "representation; the observer will not produce data");
}

void KineticEnergySpectrum::process(core::Index step, int /*parity*/) const
{
    if (path_.empty() || services_ == nullptr)
        return;
    const IMomentServices* moment = services_->moment();
    if (moment == nullptr)
        return;

    // 主线程只做 staging：把速度分量拷进任务自有的缓冲区，FFT 与写文件都
    // 在后台线程完成。
    auto stage = std::make_shared<MomentSpectrumStage>();
    moment->stage_spectrum(*stage);
    if (stage->velocity.empty())
        return;

    const std::string path = path_;
    const std::size_t payload =
        stage->velocity.size() * sizeof(core::real_t);
    auto task = [stage, path, step]() -> bool {
        std::ofstream out(path, std::ios::app);
        if (!out.is_open())
            return false;
        opencal::observers::moment::write_spectrum(
            stage->velocity, stage->nx, stage->ny, stage->nz, stage->dim,
            step, out);
        return static_cast<bool>(out);
    };

    // 追加型输出必须保序：多个采样步写同一个文件，乱序会破坏可复现性。
    // 通道由产物类别决定，观察器不再自己判断有没有队列。
    io::StagedArtifact artifact;
    artifact.cls = io::ArtifactClass::SpectrumAppend;
    artifact.step = step;
    artifact.paths = {path};
    artifact.bytes = payload;
    artifact.commit = std::move(task);
    sink_.publish(std::move(artifact));
}

} // namespace opencal::observers
