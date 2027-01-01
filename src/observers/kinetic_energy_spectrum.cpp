#include <OpenCAL/observers/kinetic_energy_spectrum.hpp>

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/sampling.hpp>

#include <fstream>
#include <memory>
#include <stdexcept>
#include <utility>

namespace opencal::observers
{

    void KineticEnergySpectrum::configure_impl(const pipeline::ObserverFactoryArgs &args)
    {
        services_ = &args.services;
        sink_ = args.sim.export_sink();
        path_ = args.output_path;

        // 能谱是全局归约后的单份结果，只由 rank 0 创建与追加；其余 rank 若也
        // 打开同一路径会各自截断或交错写入，多次运行的字节内容因此不稳定。
        const auto &mpi = communication::MpiGuard::instance();
        writer_ = !mpi.enabled() || mpi.rank() == 0;
        if (writer_)
        {
            std::ofstream out(path_);
            if (!out.good())
            {
                open_failed_ = true;
            }
            else
            {
                out << "Step,Shell,Energy\n";
                out.flush();
                if (!out.good())
                    open_failed_ = true;
            }
        }

        if (writer_ && args.services.moment() == nullptr)
            OPENCAL_WARN("KineticEnergySpectrum requires the moment "
                         "representation; the observer will not produce data");
    }

    void KineticEnergySpectrum::process(core::Index step, int /*parity*/) const
    {
        last_step_ = step;
        if (services_ == nullptr)
            return;
        const IMomentServices *moment = services_->moment();
        if (moment == nullptr)
            return;

        // 主线程只做 staging：把速度分量拷进任务自有的缓冲区，FFT 与写文件都
        // 在后台线程完成。staging 内部的全局归约要求每个 rank 都参与，因此
        // 非写出 rank 也必须走到这里，只是不发布写文件任务。
        auto stage = std::make_shared<MomentSpectrumStage>();
        moment->stage_spectrum(*stage);
        if (!writer_)
            return;

        if (open_failed_)
        {
            const std::string path = path_;
            failure_reported_ = true;
            // 打开失败不能退化成「没有这份产物」：参与完本步归约后发布必败的
            // 追加任务，让执行器 drain 或立即模式的 publish 按 Fatal 上报。
            sink_.publish(io::staged_artifact(
                io::ArtifactClass::SpectrumAppend, step, {path}, 0, [path]() -> bool
                { throw std::runtime_error("cannot open '" + path + "' for writing"); }));
            return;
        }
        if (stage->velocity.empty() && !stage->has_shell_energy)
            return;

        const std::string path = path_;
        const std::size_t payload = stage->has_shell_energy
                                        ? stage->shell_energy.size() * sizeof(double)
                                        : stage->velocity.size() * sizeof(core::real_t);
        auto writer = [path, step](const MomentSpectrumStage &staged) -> bool
        {
            std::ofstream out(path, std::ios::app);
            if (!out.is_open())
                return false;
            if (staged.has_shell_energy)
            {
                opencal::observers::moment::write_spectrum_shells(step, staged.shell_max,
                                                                  staged.shell_energy, out);
            }
            else
            {
                opencal::observers::moment::write_spectrum(staged.velocity, staged.nx, staged.ny,
                                                           staged.nz, staged.dim, step, out);
            }
            return static_cast<bool>(out);
        };

        // 追加型输出必须保序：多个采样步写同一个文件，乱序会破坏可复现性。
        // 通道由产物类别决定，观察器不再自己判断有没有队列。
        sink_.publish(io::staged_artifact_with(io::ArtifactClass::SpectrumAppend, step, {path},
                                               payload, std::move(stage), std::move(writer)));
    }

    void KineticEnergySpectrum::finalize()
    {
        // 配置阶段打开失败通常由首次采样上报；若运行在观察器被调度前就结束，
        // 缺文件的输出集不能看起来成功，这里补发同一个必败产物。只有写出 rank
        // 拥有打开失败，非写出 rank 不发布，也不需要集合通信。
        if (!open_failed_ || failure_reported_ || !writer_)
            return;
        failure_reported_ = true;
        const std::string path = path_;
        const core::Index step = last_step_;
        sink_.publish(io::staged_artifact(
            io::ArtifactClass::SpectrumAppend, step, {path}, 0, [path]() -> bool
            { throw std::runtime_error("cannot open '" + path + "' for writing"); }));
    }

} // namespace opencal::observers
