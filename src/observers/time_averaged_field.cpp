#include <OpenCAL/observers/time_averaged_field.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

#include <charconv>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace opencal::observers {

namespace {

/// 与 std::ostream 默认浮点输出（general，精度 6）相同的数字，但写进预分配
/// 缓冲：每个值不再触发一次格式化状态机。
void append_real(std::string& out, core::real_t value)
{
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf), value,
                                   std::chars_format::general, 6);
    out.append(buf, res.ptr);
}

void append_int(std::string& out, int value)
{
    char buf[16];
    const auto res = std::to_chars(buf, buf + sizeof(buf), value);
    out.append(buf, res.ptr);
}

void append_csv_prefix(std::string& out, int gx, int gy, int gz)
{
    append_int(out, gx);
    out += ',';
    append_int(out, gy);
    out += ',';
    append_int(out, gz);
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
            append_real(velocity, mean_ux[i]);
            velocity += ',';
            append_real(velocity, mean_uy[i]);
            velocity += ',';
            append_real(velocity, mean_uz[i]);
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
            append_real(stress, Rxx);
            stress += ',';
            append_real(stress, Ryy);
            stress += ',';
            append_real(stress, Rzz);
            stress += ',';
            append_real(stress, Rxy);
            stress += ',';
            append_real(stress, Rxz);
            stress += ',';
            append_real(stress, Ryz);
            stress += ',';
            append_real(stress, k);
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
            append_real(density, mean_rho[i]);
            density += ',';
            append_real(density, cs_sq * mean_rho[i]);
            density += '\n';
        }
        return write_file(mean_density_path, density);
    }
};

void deliver_output(std::shared_ptr<BlockOutput> job, core::Index step,
                    io::AsyncExportQueue* queue)
{
    if (queue == nullptr) {
        job->write();
        return;
    }
    queue->submit(step, job->staged_bytes(), [job]() {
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

    accumulators_.clear();
    for (auto& target : make_sample_targets(args.sim)) {
        target.nodes = collect_inner_nodes(target);
        if (target.nodes.empty())
            continue;
        BlockAccumulator acc;
        acc.target = std::move(target);
        accumulators_.push_back(std::move(acc));
    }
    allocate_accumulators();
}

void TimeAveragedField::finalize() {
    if (finalized_) return;
    finalized_ = true;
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
        // 全局坐标在主线程算好：后台任务不读块拓扑，也不需要块一直存活。
        for (std::size_t k = 0; k < nodes; ++k) {
            int gx = 0, gy = 0, gz = 0;
            target_global_coords(acc.target, acc.target.nodes[k], gx, gy, gz);
            job->gx[k] = gx;
            job->gy[k] = gy;
            job->gz[k] = gz;
        }

        // move 出冻结的累加器：既避免复制整块数据，也让析构阶段无事可做。
        job->mean_ux = std::move(acc.mean_ux);
        job->mean_uy = std::move(acc.mean_uy);
        job->mean_uz = std::move(acc.mean_uz);
        job->mean_rho = std::move(acc.mean_rho);
        job->Ruu = std::move(acc.Ruu);
        job->Rvv = std::move(acc.Rvv);
        job->Rww = std::move(acc.Rww);
        job->Ruv = std::move(acc.Ruv);
        job->Ruw = std::move(acc.Ruw);
        job->Rvw = std::move(acc.Rvw);

        deliver_output(std::move(job), last_step_, queue_);
    }
}

std::vector<core::real_t> TimeAveragedField::compute(core::Index step, int /*parity*/) const {
    if (step < start_step_ || accumulators_.empty() || finalized_) {
        return {0.0, 0.0, 0.0};
    }

    ++sample_count_;
    last_step_ = step;
    core::real_t inv_n = 1.0 / static_cast<core::real_t>(sample_count_);

    core::real_t total_k = 0.0;
    core::real_t max_R = 0.0;

    for (auto& acc : accumulators_) {
        const auto view = live_macro(acc.target, services_);
        if (!view)
            continue;
        // 只累计本块自有区：halo 是相邻块的副本，计入会把边界格子统计两遍。
        for (auto idx : acc.target.nodes) {
            core::real_t rho = view->rho(idx);
            core::real_t ux = view->ux(idx);
            core::real_t uy = view->uy(idx);
            core::real_t uz = view->uz(idx);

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
    std::string base = prefix_;
    if (accumulators_.size() > 1) {
        const auto* block = accumulators_[index].target.block;
        base += "block" + std::to_string(block != nullptr ? block->block_id() : 0) + "_";
    }
    return mpi_safe_path(base + name);
}

} // namespace opencal::observers
