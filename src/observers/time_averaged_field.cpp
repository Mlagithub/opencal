#include <OpenCAL/observers/time_averaged_field.hpp>
#include <OpenCAL/observers/output_naming.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/csv_format.hpp>

#include <charconv>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace opencal::observers {

namespace {

void append_csv_prefix(std::string& out, int gx, int gy, int gz)
{
    csv::append_int(out, gx);
    csv::append_separator(out);
    csv::append_int(out, gy);
    csv::append_separator(out);
    csv::append_int(out, gz);
}

/// 一块收尾文件的全部输入：坐标与已冻结的统计量都在这里，任务不再触碰
/// 累加器或块元数据。
struct BlockOutput {
    std::string mean_velocity_path;
    std::string reynolds_stress_path;
    std::string mean_density_path;

    std::vector<int> gx, gy, gz;
    std::vector<core::real_t> mean_ux, mean_uy, mean_uz, mean_rho;
    std::vector<core::real_t> Ruu, Rvv, Rww, Ruv, Ruw, Rvw;
    core::real_t inv_n = 0.0;

    std::size_t staged_bytes() const
    {
        return (mean_ux.size() + mean_uy.size() + mean_uz.size() +
                mean_rho.size() + Ruu.size() + Rvv.size() + Rww.size() +
                Ruv.size() + Ruw.size() + Rvw.size()) *
               sizeof(core::real_t);
    }

    static bool write_file(const std::string& path, const std::string& body)
    {
        std::ofstream out(path);
        if (!out.is_open())
            return false;
        out.write(body.data(), static_cast<std::streamsize>(body.size()));
        return out.good();
    }

    bool write() const
    {
        const std::size_t nodes = mean_ux.size();

        std::string velocity;
        velocity.reserve(32 + nodes * 64);
        velocity += "x,y,z,ux,uy,uz\n";
        for (std::size_t i = 0; i < nodes; ++i) {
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
        for (std::size_t i = 0; i < nodes; ++i) {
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
        for (std::size_t i = 0; i < nodes; ++i) {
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
                    io::AsyncExportQueue* queue)
{
    // 时间平均是本次运行的正式输出，写失败按致命处理：同步路径直接抛出，
    // 异步路径由队列记账、drain() 带步号报错并让运行失败。
    if (queue == nullptr) {
        if (!job->write())
            throw std::runtime_error("TimeAveragedField: cannot write " +
                                     job->mean_velocity_path);
        return;
    }
    queue->submit(step, job->staged_bytes(), "finalize", [job]() {
        if (!job->write())
            throw std::runtime_error(
                "TimeAveragedField: cannot write " +
                job->mean_velocity_path);
    });
}

} // namespace

void TimeAveragedField::configure_impl(const pipeline::ObserverFactoryArgs& args)
{
    configure_csv(std::string(args.output_path), args.interval,
                  {"MeanK", "MaxReynoldsStress", "SampleCount"},
                  /*is_global_reduced=*/false);

    services_ = &args.services;
    queue_ = args.sim.io_queue.get();
    start_step_ = static_cast<core::Index>(
        core::get_val_or<int64_t>(args.config, "start_step", int64_t(1000)));

    // Extract prefix from output_path
    auto pos = args.output_path.rfind('.');
    if (pos != std::string_view::npos) {
        prefix_ = std::string(args.output_path.substr(0, pos)) + "_";
    } else {
        prefix_ = std::string(args.output_path) + "_";
    }

    // 多块与否只能按分解拓扑回答：某个块恰好没有自有区节点时，文件名不能
    // 因此换一套，否则同一算例两次运行（空块有无不同）会产出两批名字。
    multi_block_ = naming::multi_block_output(args.sim);

    accumulators_.clear();
    block_ids_.clear();
    for (auto& target : make_sample_targets(args.sim)) {
        target.nodes = collect_inner_nodes(target);
        if (target.nodes.empty())
            continue;
        block_ids_.push_back(target.block != nullptr
                                 ? target.block->block_id()
                                 : core::Index(0));
        BlockAccumulator acc;
        acc.target = std::move(target);
        accumulators_.push_back(std::move(acc));
    }
    allocate_accumulators();
}

void TimeAveragedField::finalize() {
    if (finalized_) return;
    finalized_ = true;
    // 自己的时间序列 CSV 也走批量缓冲：收尾入口顺手把它刷干净，强杀时
    // 最多丢掉尚未攒够一批的行。
    CsvTimeSeriesObserver::finalize();
    if (prefix_.empty() || sample_count_ == 0 || accumulators_.empty()) return;

    const core::real_t n = static_cast<core::real_t>(sample_count_);
    for (std::size_t bi = 0; bi < accumulators_.size(); ++bi) {
        auto& acc = accumulators_[bi];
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
        for (std::size_t k = 0; k < nodes; ++k) {
            const core::Index idx = acc.target.nodes[k];
            int gx = 0, gy = 0, gz = 0;
            target_global_coords(acc.target, idx, gx, gy, gz);
            job->gx[k] = gx;
            job->gy[k] = gy;
            job->gz[k] = gz;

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

        deliver_output(std::move(job), last_step_, queue_);
    }
}

std::vector<core::real_t> TimeAveragedField::compute(core::Index step, int /*parity*/) const {
    if (step < start_step_ || accumulators_.empty() || finalized_) {
        return {0.0, 0.0, 0.0};
    }

    // 每块只取一次宏观场。任一块拿不到就整次采样作废：只累计拿到视图的那些
    // 块会让均值与应力悄悄只覆盖一部分子域，输出看上去仍然是合理数值。
    std::vector<std::optional<domain::MacroFieldView>> views;
    views.reserve(accumulators_.size());
    for (const auto& acc : accumulators_)
        views.push_back(live_macro(acc.target, services_));

    for (std::size_t bi = 0; bi < views.size(); ++bi) {
        if (views[bi])
            continue;
        // 同一步内多个块缺视图只提示一次，否则每步刷屏。
        if (warned_step_ != step) {
            warned_step_ = step;
            OPENCAL_WARN("TimeAveragedField: block ",
                         accumulators_[bi].target.block != nullptr
                             ? static_cast<long long>(
                                   accumulators_[bi].target.block->block_id())
                             : -1LL,
                         " has no macro field at step ", static_cast<long long>(step),
                         "; the whole sample is skipped");
        }
        return {};
    }

    ++sample_count_;
    last_step_ = step;
    core::real_t inv_n = 1.0 / static_cast<core::real_t>(sample_count_);

    core::real_t total_k = 0.0;
    core::real_t max_R = 0.0;

    for (std::size_t bi = 0; bi < accumulators_.size(); ++bi) {
        auto& acc = accumulators_[bi];
        const auto& view = *views[bi];
        // 只累计本块自有区：halo 是相邻块的副本，计入会把边界格子统计两遍。
        for (auto idx : acc.target.nodes) {
            core::real_t rho = view.rho(idx);
            core::real_t ux = view.ux(idx);
            core::real_t uy = view.uy(idx);
            core::real_t uz = view.uz(idx);

            core::real_t delta_ux = ux - acc.mean_ux[idx];
            core::real_t delta_uy = uy - acc.mean_uy[idx];
            core::real_t delta_uz = uz - acc.mean_uz[idx];
            core::real_t delta_rho = rho - acc.mean_rho[idx];

            acc.mean_ux[idx]  += delta_ux  * inv_n;
            acc.mean_uy[idx]  += delta_uy  * inv_n;
            acc.mean_uz[idx]  += delta_uz  * inv_n;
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
            if (n > 1) {
                core::real_t n_inv = 1.0 / (n - 1.0);
                core::real_t k_local = 0.5 * (acc.Ruu[idx] + acc.Rvv[idx] +
                                              acc.Rww[idx]) * n_inv;
                total_k += k_local;

                core::real_t R_max = std::max({std::abs(acc.Ruu[idx]),
                    std::abs(acc.Rvv[idx]), std::abs(acc.Rww[idx]),
                    std::abs(acc.Ruv[idx]), std::abs(acc.Ruw[idx]),
                    std::abs(acc.Rvw[idx])}) * n_inv;
                if (R_max > max_R) max_R = R_max;
            }
        }
    }

    // 时间序列里的 k 与最大应力描述整个算例，不能只报本 rank 的块。
    total_k = communication::global_sum(total_k);
    max_R = communication::global_max(max_R);
    return {total_k, max_R, static_cast<core::real_t>(sample_count_)};
}

void TimeAveragedField::allocate_accumulators() {
    for (auto& acc : accumulators_) {
        // 力矩表示没有常驻视图，累加器仍按本块的节点数分配：services 现算的
        // 宏观场与块内存是同一套下标。
        core::Index n = 0;
        if (acc.target.view)
            n = acc.target.view->num_nodes();
        else if (acc.target.block != nullptr)
            n = acc.target.block->num_nodes();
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

std::string TimeAveragedField::block_file(std::size_t index, const char* name) const {
    const core::Index block_id =
        index < block_ids_.size() ? block_ids_[index] : core::Index(0);
    const naming::PieceKey key = naming::local_key(block_id, multi_block_);
    return naming::tagged_path(prefix_ + name, key);
}

} // namespace opencal::observers
