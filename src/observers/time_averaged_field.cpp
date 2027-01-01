#include <OpenCAL/observers/time_averaged_field.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/io/atomic_file.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/csv_format.hpp>
#include <OpenCAL/observers/output_naming.hpp>

#include <paramweave/parameter.h>

#include <charconv>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace opencal::observers
{

    namespace
    {

        void append_csv_prefix(std::string &out, int gx, int gy, int gz)
        {
            csv::append_int(out, gx);
            csv::append_separator(out);
            csv::append_int(out, gy);
            csv::append_separator(out);
            csv::append_int(out, gz);
        }

        /// 一块收尾文件的全部输入：坐标与已冻结的统计量都在这里，任务不再触碰
        /// 累加器或块元数据。
        struct BlockOutput
        {
            std::string mean_velocity_path;
            std::string reynolds_stress_path;
            std::string mean_density_path;

            std::vector<int> gx, gy, gz;
            std::vector<core::real_t> mean_ux, mean_uy, mean_uz, mean_rho;
            std::vector<core::real_t> Ruu, Rvv, Rww, Ruv, Ruw, Rvw;
            core::real_t inv_n = 0.0;

            std::size_t staged_bytes() const
            {
                return (mean_ux.size() + mean_uy.size() + mean_uz.size() + mean_rho.size() +
                        Ruu.size() + Rvv.size() + Rww.size() + Ruv.size() + Ruw.size() +
                        Rvw.size()) *
                       sizeof(core::real_t);
            }

            /// 整文件产物统一走原子替换：读方不会看到半份 CSV，也不会看到文件短暂
            /// 消失；失败由写入方返回 false，交给产物类别表决定后果。
            static bool write_file(const std::string &path, const std::string &body)
            {
                return io::write_text_file_atomic(path, body);
            }

            bool write() const
            {
                const std::size_t nodes = mean_ux.size();

                std::string velocity;
                velocity.reserve(32 + nodes * 64);
                velocity += "x,y,z,ux,uy,uz\n";
                for (std::size_t i = 0; i < nodes; ++i)
                {
                    append_csv_prefix(velocity, gx[i], gy[i], gz[i]);
                    velocity += ',';
                    csv::append_value(velocity, mean_ux[i]);
                    velocity += ',';
                    csv::append_value(velocity, mean_uy[i]);
                    velocity += ',';
                    csv::append_value(velocity, mean_uz[i]);
                    velocity += '\n';
                }
                if (!write_file(mean_velocity_path, velocity))
                    return false;

                std::string stress;
                stress.reserve(48 + nodes * 128);
                stress += "x,y,z,Rxx,Ryy,Rzz,Rxy,Rxz,Ryz,k\n";
                for (std::size_t i = 0; i < nodes; ++i)
                {
                    const core::real_t Rxx = Ruu[i] * inv_n;
                    const core::real_t Ryy = Rvv[i] * inv_n;
                    const core::real_t Rzz = Rww[i] * inv_n;
                    const core::real_t Rxy = Ruv[i] * inv_n;
                    const core::real_t Rxz = Ruw[i] * inv_n;
                    const core::real_t Ryz = Rvw[i] * inv_n;
                    const core::real_t k = 0.5 * (Rxx + Ryy + Rzz);

                    append_csv_prefix(stress, gx[i], gy[i], gz[i]);
                    stress += ',';
                    csv::append_value(stress, Rxx);
                    stress += ',';
                    csv::append_value(stress, Ryy);
                    stress += ',';
                    csv::append_value(stress, Rzz);
                    stress += ',';
                    csv::append_value(stress, Rxy);
                    stress += ',';
                    csv::append_value(stress, Rxz);
                    stress += ',';
                    csv::append_value(stress, Ryz);
                    stress += ',';
                    csv::append_value(stress, k);
                    stress += '\n';
                }
                if (!write_file(reynolds_stress_path, stress))
                    return false;

                constexpr core::real_t cs_sq = 1.0 / 3.0;
                std::string density;
                density.reserve(24 + nodes * 48);
                density += "x,y,z,rho,p\n";
                for (std::size_t i = 0; i < nodes; ++i)
                {
                    append_csv_prefix(density, gx[i], gy[i], gz[i]);
                    density += ',';
                    csv::append_value(density, mean_rho[i]);
                    density += ',';
                    csv::append_value(density, cs_sq * mean_rho[i]);
                    density += '\n';
                }
                return write_file(mean_density_path, density);
            }
        };

        void deliver_output(std::shared_ptr<BlockOutput> job, core::Index step,
                            io::ExportSink &sink)
        {
            // 时间平均是本次运行的正式输出，写失败按致命处理：未绑定执行器时当场
            // 抛出，绑定执行器后由 drain 带步号报错并让运行失败。
            const std::size_t payload_bytes = job->staged_bytes();
            sink.publish(io::staged_artifact_with(
                io::ArtifactClass::AveragedField, step,
                {job->mean_velocity_path, job->reynolds_stress_path, job->mean_density_path},
                payload_bytes, job, [](const BlockOutput &out) { return out.write(); }));
        }

    } // namespace

    void TimeAveragedField::configure_impl(const pipeline::ObserverFactoryArgs &args)
    {
        configure_csv(std::string(args.output_path), args.interval,
                      {"MeanK", "MaxReynoldsStress", "SampleCount"},
                      /*is_global_reduced=*/false);

        // 交付入口与采样累加分开取：前者是配置期的值语义句柄，后者按块分配。
        sink_ = args.sim.export_sink();
        start_step_ = static_cast<core::Index>(
            paramweave::get_or_default<paramweave::ExecutionObserversAnyStartStepKey>(args.config));

        // Extract prefix from output_path
        auto pos = args.output_path.rfind('.');
        if (pos != std::string_view::npos)
        {
            prefix_ = std::string(args.output_path.substr(0, pos)) + "_";
        }
        else
        {
            prefix_ = std::string(args.output_path) + "_";
        }

        // 采样过滤与输出命名必须在同一次推导里定稿：块号与多块标记来自分解
        // 拓扑，空块被跳过采样但不改变其余块的名字。
        configure_output_layout(args.sim, args.services);
        allocate_accumulators();
    }

    void TimeAveragedField::configure_direct(std::vector<SampleTarget> targets,
                                             std::string prefix)
    {
        prefix_ = std::move(prefix);
        accumulators_.clear();
        for (auto &target : targets)
        {
            BlockAccumulator acc;
            acc.target = std::move(target);
            accumulators_.push_back(std::move(acc));
        }
        allocate_accumulators();
    }

    void TimeAveragedField::configure_output_layout(const SimulationAssembly &sim,
                                                    const IObservationServices &services)
    {
        auto layout = SamplingView().derive_output_layout(sim, services);
        output_base_ = layout.base;
        block_ids_ = std::move(layout.block_ids);
        accumulators_.clear();
        for (auto &target : layout.targets)
        {
            BlockAccumulator acc;
            acc.target = std::move(target);
            accumulators_.push_back(std::move(acc));
        }
    }

    void TimeAveragedField::finalize()
    {
        if (finalized_)
            return;
        finalized_ = true;
        // 自己的时间序列 CSV 也走批量缓冲：收尾入口顺手把它刷干净，强杀时
        // 最多丢掉尚未攒够一批的行。
        CsvTimeSeriesObserver::finalize();
        if (prefix_.empty() || sample_count_ == 0 || accumulators_.empty())
            return;

        const core::real_t n = static_cast<core::real_t>(sample_count_);
        for (std::size_t bi = 0; bi < accumulators_.size(); ++bi)
        {
            auto &acc = accumulators_[bi];
            auto job = std::make_shared<BlockOutput>();
            job->mean_velocity_path = block_file(bi, "mean_velocity.csv");
            job->reynolds_stress_path = block_file(bi, "reynolds_stress.csv");
            job->mean_density_path = block_file(bi, "mean_density.csv");
            job->inv_n = (n > 1.0) ? (1.0 / (n - 1.0)) : 0.0;

            const std::size_t nodes = acc.target.nodes.size();
            job->gx.resize(nodes);
            job->gy.resize(nodes);
            job->gz.resize(nodes);
            // 累加器按块内内存下标分配（含 halo 与包络），而文件只覆盖自有区节点。
            // 这里按 target.nodes 重排成紧凑数组：写文件的行号与坐标一一对应，
            // 后台任务也不再需要块拓扑。
            job->mean_ux.reserve(nodes);
            job->mean_uy.reserve(nodes);
            job->mean_uz.reserve(nodes);
            job->mean_rho.reserve(nodes);
            job->Ruu.reserve(nodes);
            job->Rvv.reserve(nodes);
            job->Rww.reserve(nodes);
            job->Ruv.reserve(nodes);
            job->Ruw.reserve(nodes);
            job->Rvw.reserve(nodes);
            const SamplingView sampling;
            for (std::size_t k = 0; k < nodes; ++k)
            {
                const core::Index idx = acc.target.nodes[k];
                const core::LatticeIndex cell = sampling.to_global(acc.target, idx);
                job->gx[k] = cell.x;
                job->gy[k] = cell.y;
                job->gz[k] = cell.z;

                job->mean_ux.push_back(acc.mean_ux[idx]);
                job->mean_uy.push_back(acc.mean_uy[idx]);
                job->mean_uz.push_back(acc.mean_uz[idx]);
                job->mean_rho.push_back(acc.mean_rho[idx]);
                job->Ruu.push_back(acc.Ruu[idx]);
                job->Rvv.push_back(acc.Rvv[idx]);
                job->Rww.push_back(acc.Rww[idx]);
                job->Ruv.push_back(acc.Ruv[idx]);
                job->Ruw.push_back(acc.Ruw[idx]);
                job->Rvw.push_back(acc.Rvw[idx]);
            }

            // 数据已交付，累加器不再需要：析构阶段不会有任何写盘动作。
            acc = BlockAccumulator{};

            deliver_output(std::move(job), last_step_, sink_);
        }
    }

    std::vector<core::real_t> TimeAveragedField::compute(core::Index step, int /*parity*/) const
    {
        if (step < start_step_ || finalized_)
        {
            return {0.0, 0.0, 0.0};
        }

        // 每块只取一次宏观场。任一块拿不到就整次采样作废：只累计拿到视图的那些
        // 块会让均值与应力悄悄只覆盖一部分子域，输出看上去仍然是合理数值。
        std::vector<std::optional<domain::MacroFieldView>> views;
        views.reserve(accumulators_.size());
        // 空块分解下本 rank 可能没有任何累加器，这不算缺视图：它照常参与
        // 可用性判定与末尾归约，只是贡献为零。
        bool local_available = true;
        const SamplingView sampling;
        for (const auto &acc : accumulators_)
        {
            auto view = sampling.live_macro(acc.target);
            if (!view)
                local_available = false;
            views.push_back(std::move(view));
        }

        // 必须在改动累加器与 sample_count_ 之前知道所有 rank 是否都能采样：
        // 缺视图的 rank 若提前返回，其余 rank 会停在本次采样末尾的求和/最大
        // 归约上。多这一次逻辑与归约换来无需「先累加再回滚」整份累加器，
        // 而且可用性判定对全部 rank 一致，作废时本地状态保持原样。
        if (!communication::global_land(local_available))
        {
            // 同一步内多个块缺视图只提示一次，否则每步刷屏。
            if (warned_step_ != step)
            {
                warned_step_ = step;
                OPENCAL_WARN("TimeAveragedField: macro field unavailable for at "
                             "least one block at step ",
                             static_cast<long long>(step), "; the whole sample is skipped");
            }
            return {};
        }

        if (accumulators_.empty())
        {
            // 没有累加器也要进入末尾两次归约，否则其他 rank 会等在归约上；
            // 零贡献不改变全局总量，也不计入本 rank 的样本数。
            (void)communication::global_sum(core::real_t(0));
            (void)communication::global_max(core::real_t(0));
            return {0.0, 0.0, 0.0};
        }

        ++sample_count_;
        last_step_ = step;
        core::real_t inv_n = 1.0 / static_cast<core::real_t>(sample_count_);

        core::real_t total_k = 0.0;
        core::real_t max_R = 0.0;

        for (std::size_t bi = 0; bi < accumulators_.size(); ++bi)
        {
            auto &acc = accumulators_[bi];
            const auto &view = *views[bi];
            // 只累计本块自有区：halo 是相邻块的副本，计入会把边界格子统计两遍。
            for (auto idx : acc.target.nodes)
            {
                core::real_t rho = view.rho(idx);
                core::real_t ux = view.ux(idx);
                core::real_t uy = view.uy(idx);
                core::real_t uz = view.uz(idx);

                core::real_t delta_ux = ux - acc.mean_ux[idx];
                core::real_t delta_uy = uy - acc.mean_uy[idx];
                core::real_t delta_uz = uz - acc.mean_uz[idx];
                core::real_t delta_rho = rho - acc.mean_rho[idx];

                acc.mean_ux[idx] += delta_ux * inv_n;
                acc.mean_uy[idx] += delta_uy * inv_n;
                acc.mean_uz[idx] += delta_uz * inv_n;
                acc.mean_rho[idx] += delta_rho * inv_n;

                core::real_t delta_ux_new = ux - acc.mean_ux[idx];
                core::real_t delta_uy_new = uy - acc.mean_uy[idx];
                core::real_t delta_uz_new = uz - acc.mean_uz[idx];

                acc.Ruu[idx] += delta_ux * delta_ux_new;
                acc.Rvv[idx] += delta_uy * delta_uy_new;
                acc.Rww[idx] += delta_uz * delta_uz_new;
                acc.Ruv[idx] += delta_ux * delta_uy_new;
                acc.Ruw[idx] += delta_ux * delta_uz_new;
                acc.Rvw[idx] += delta_uy * delta_uz_new;

                core::real_t n = static_cast<core::real_t>(sample_count_);
                if (n > 1)
                {
                    core::real_t n_inv = 1.0 / (n - 1.0);
                    core::real_t k_local =
                        0.5 * (acc.Ruu[idx] + acc.Rvv[idx] + acc.Rww[idx]) * n_inv;
                    total_k += k_local * acc.target.volume_weight;

                    core::real_t R_max =
                        (std::max)({std::abs(acc.Ruu[idx]), std::abs(acc.Rvv[idx]),
                                    std::abs(acc.Rww[idx]), std::abs(acc.Ruv[idx]),
                                    std::abs(acc.Ruw[idx]), std::abs(acc.Rvw[idx])}) *
                        n_inv;
                    if (R_max > max_R)
                        max_R = R_max;
                }
            }
        }

        // 时间序列里的 k 与最大应力描述整个算例，不能只报本 rank 的块。
        total_k = communication::global_sum(total_k);
        max_R = communication::global_max(max_R);
        return {total_k, max_R, static_cast<core::real_t>(sample_count_)};
    }

    void TimeAveragedField::allocate_accumulators()
    {
        for (auto &acc : accumulators_)
        {
            // 力矩表示没有常驻视图，累加器仍按本块的节点数分配：services 现算的
            // 宏观场与块内存是同一套下标。无块目标（单测）按视图尺寸展开。
            const SamplingView sampling;
            const core::Index n = sampling.box(acc.target).volume();
            acc.mean_ux.resize(n, 0.0);
            acc.mean_uy.resize(n, 0.0);
            acc.mean_uz.resize(n, 0.0);
            acc.mean_rho.resize(n, 0.0);

            acc.Ruu.resize(n, 0.0);
            acc.Rvv.resize(n, 0.0);
            acc.Rww.resize(n, 0.0);
            acc.Ruv.resize(n, 0.0);
            acc.Ruw.resize(n, 0.0);
            acc.Rvw.resize(n, 0.0);
        }
    }

    std::string TimeAveragedField::block_file(std::size_t index, const char *name) const
    {
        const core::Index block_id = index < block_ids_.size() ? block_ids_[index] : core::Index(0);
        return naming::tagged_path(prefix_ + name, naming::key_for_block(output_base_, block_id));
    }

} // namespace opencal::observers
