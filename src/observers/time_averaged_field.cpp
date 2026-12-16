#include <OpenCAL/observers/time_averaged_field.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

void TimeAveragedField::configure_impl(const pipeline::ObserverFactoryArgs& args)
{
    configure_csv(std::string(args.output_path), args.interval,
                  {"MeanK", "MaxReynoldsStress", "SampleCount"},
                  /*is_global_reduced=*/false);

    services_ = &args.services;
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

void TimeAveragedField::finalize() const {
    if (sample_count_ == 0) return;
    write_mean_velocity();
    write_reynolds_stress();
    write_mean_density();
}

std::vector<core::real_t> TimeAveragedField::compute(core::Index step, int /*parity*/) const {
    if (step < start_step_ || accumulators_.empty()) {
        return {0.0, 0.0, 0.0};
    }

    ++sample_count_;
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

void TimeAveragedField::write_mean_velocity() const {
    if (prefix_.empty()) return;
    for (std::size_t bi = 0; bi < accumulators_.size(); ++bi) {
        const auto& acc = accumulators_[bi];
        std::ofstream out(block_file(bi, "mean_velocity.csv"));
        if (!out.is_open()) continue;

        out << "x,y,z,ux,uy,uz\n";
        for (auto idx : acc.target.nodes) {
            int gx, gy, gz;
            target_global_coords(acc.target, idx, gx, gy, gz);
            out << gx << "," << gy << "," << gz << ","
                << acc.mean_ux[idx] << "," << acc.mean_uy[idx] << ","
                << acc.mean_uz[idx] << "\n";
        }
    }
}

void TimeAveragedField::write_reynolds_stress() const {
    if (prefix_.empty()) return;
    core::real_t n = static_cast<core::real_t>(sample_count_);
    core::real_t inv_n = (n > 1) ? (1.0 / (n - 1.0)) : 0.0;

    for (std::size_t bi = 0; bi < accumulators_.size(); ++bi) {
        const auto& acc = accumulators_[bi];
        std::ofstream out(block_file(bi, "reynolds_stress.csv"));
        if (!out.is_open()) continue;

        out << "x,y,z,Rxx,Ryy,Rzz,Rxy,Rxz,Ryz,k\n";
        for (auto idx : acc.target.nodes) {
            int gx, gy, gz;
            target_global_coords(acc.target, idx, gx, gy, gz);
            core::real_t Rxx = acc.Ruu[idx] * inv_n;
            core::real_t Ryy = acc.Rvv[idx] * inv_n;
            core::real_t Rzz = acc.Rww[idx] * inv_n;
            core::real_t Rxy = acc.Ruv[idx] * inv_n;
            core::real_t Rxz = acc.Ruw[idx] * inv_n;
            core::real_t Ryz = acc.Rvw[idx] * inv_n;
            core::real_t k = 0.5 * (Rxx + Ryy + Rzz);

            out << gx << "," << gy << "," << gz << ","
                << Rxx << "," << Ryy << "," << Rzz << ","
                << Rxy << "," << Rxz << "," << Ryz << ","
                << k << "\n";
        }
    }
}

void TimeAveragedField::write_mean_density() const {
    if (prefix_.empty()) return;
    constexpr core::real_t cs_sq = 1.0 / 3.0;
    for (std::size_t bi = 0; bi < accumulators_.size(); ++bi) {
        const auto& acc = accumulators_[bi];
        std::ofstream out(block_file(bi, "mean_density.csv"));
        if (!out.is_open()) continue;

        out << "x,y,z,rho,p\n";
        for (auto idx : acc.target.nodes) {
            int gx, gy, gz;
            target_global_coords(acc.target, idx, gx, gy, gz);
            out << gx << "," << gy << "," << gz << ","
                << acc.mean_rho[idx] << ","
                << cs_sq * acc.mean_rho[idx] << "\n";
        }
    }
}

} // namespace opencal::observers
