#include <OpenCAL/observers/time_averaged_field.hpp>
#include <OpenCAL/domain/block.hpp>

namespace opencal::observers {

TimeAveragedField::TimeAveragedField(const domain::MacroView& macro,
                  core::Index interval,
                  core::Index start_step,
                  const std::string& filepath,
                  const std::string& prefix)
    : CsvTimeSeriesObserver(filepath, interval,
                            {"MeanK", "MaxReynoldsStress", "SampleCount"},
                            false),
      macro_(&macro),
      start_step_(start_step),
      prefix_(prefix)
{
    num_nodes_ = macro_->nx() * macro_->ny() * macro_->nz();
    allocate_accumulators();
}

void TimeAveragedField::configure(const pipeline::ObserverFactoryArgs& args)
{
    configure_csv(std::string(args.output_path), args.interval,
                  {"MeanK", "MaxReynoldsStress", "SampleCount"},
                  /*is_global_reduced=*/false);

    if (!args.sim.distributions.empty() && args.sim.distributions[0].macro_view)
        macro_ = &*args.sim.distributions[0].macro_view;

    start_step_ = static_cast<core::Index>(
        core::get_val_or<int64_t>(args.config, "start_step", int64_t(1000)));

    // Extract prefix from output_path
    auto pos = args.output_path.rfind('.');
    if (pos != std::string_view::npos) {
        prefix_ = std::string(args.output_path.substr(0, pos)) + "_";
    } else {
        prefix_ = std::string(args.output_path) + "_";
    }

    if (macro_) {
        num_nodes_ = macro_->nx() * macro_->ny() * macro_->nz();
        allocate_accumulators();
    }
}

void TimeAveragedField::finalize() const {
    if (sample_count_ == 0) return;
    write_mean_velocity();
    write_reynolds_stress();
    write_mean_density();
}

std::vector<core::real_t> TimeAveragedField::compute(core::Index step, int /*parity*/) const {
    if (step < start_step_ || !macro_) {
        return {0.0, 0.0, 0.0};
    }

    ++sample_count_;
    core::real_t inv_n = 1.0 / static_cast<core::real_t>(sample_count_);

    core::real_t total_k = 0.0;
    core::real_t max_R = 0.0;

    for (core::Index idx = 0; idx < num_nodes_; ++idx) {
        core::real_t rho = macro_->rho(idx);
        core::real_t ux = macro_->ux(idx);
        core::real_t uy = macro_->uy(idx);
        core::real_t uz = macro_->uz(idx);

        core::real_t delta_ux = ux - mean_ux_[idx];
        core::real_t delta_uy = uy - mean_uy_[idx];
        core::real_t delta_uz = uz - mean_uz_[idx];
        core::real_t delta_rho = rho - mean_rho_[idx];

        mean_ux_[idx]  += delta_ux  * inv_n;
        mean_uy_[idx]  += delta_uy  * inv_n;
        mean_uz_[idx]  += delta_uz  * inv_n;
        mean_rho_[idx] += delta_rho * inv_n;

        core::real_t delta_ux_new = ux - mean_ux_[idx];
        core::real_t delta_uy_new = uy - mean_uy_[idx];
        core::real_t delta_uz_new = uz - mean_uz_[idx];

        Ruu_[idx] += delta_ux * delta_ux_new;
        Rvv_[idx] += delta_uy * delta_uy_new;
        Rww_[idx] += delta_uz * delta_uz_new;
        Ruv_[idx] += delta_ux * delta_uy_new;
        Ruw_[idx] += delta_ux * delta_uz_new;
        Rvw_[idx] += delta_uy * delta_uz_new;

        core::real_t n = static_cast<core::real_t>(sample_count_);
        if (n > 1) {
            core::real_t n_inv = 1.0 / (n - 1.0);
            core::real_t k_local = 0.5 * (Ruu_[idx] + Rvv_[idx] + Rww_[idx]) * n_inv;
            total_k += k_local;

            core::real_t R_max = std::max({std::abs(Ruu_[idx]), std::abs(Rvv_[idx]),
                std::abs(Rww_[idx]), std::abs(Ruv_[idx]),
                std::abs(Ruw_[idx]), std::abs(Rvw_[idx])}) * n_inv;
            if (R_max > max_R) max_R = R_max;
        }
    }

    return {total_k, max_R, static_cast<core::real_t>(sample_count_)};
}

void TimeAveragedField::allocate_accumulators() {
    mean_ux_.resize(num_nodes_, 0.0);
    mean_uy_.resize(num_nodes_, 0.0);
    mean_uz_.resize(num_nodes_, 0.0);
    mean_rho_.resize(num_nodes_, 0.0);

    Ruu_.resize(num_nodes_, 0.0);
    Rvv_.resize(num_nodes_, 0.0);
    Rww_.resize(num_nodes_, 0.0);
    Ruv_.resize(num_nodes_, 0.0);
    Ruw_.resize(num_nodes_, 0.0);
    Rvw_.resize(num_nodes_, 0.0);
}

void TimeAveragedField::write_mean_velocity() const {
    if (prefix_.empty() || !macro_) return;
    std::string fname = prefix_ + "mean_velocity.csv";
    std::ofstream out(fname);
    if (!out.is_open()) return;

    out << "x,y,z,ux,uy,uz\n";
    for (core::Index iz = 0; iz < macro_->nz(); ++iz) {
        for (core::Index iy = 0; iy < macro_->ny(); ++iy) {
            for (core::Index ix = 0; ix < macro_->nx(); ++ix) {
                core::Index idx = domain::BlockDomain::coord_to_index_static(
                    ix, iy, iz, macro_->nx(), macro_->ny());
                out << ix << "," << iy << "," << iz << ","
                    << mean_ux_[idx] << "," << mean_uy_[idx] << ","
                    << mean_uz_[idx] << "\n";
            }
        }
    }
}

void TimeAveragedField::write_reynolds_stress() const {
    if (prefix_.empty() || !macro_) return;
    std::string fname = prefix_ + "reynolds_stress.csv";
    std::ofstream out(fname);
    if (!out.is_open()) return;

    core::real_t n = static_cast<core::real_t>(sample_count_);
    core::real_t inv_n = (n > 1) ? (1.0 / (n - 1.0)) : 0.0;

    out << "x,y,z,Rxx,Ryy,Rzz,Rxy,Rxz,Ryz,k\n";
    for (core::Index iz = 0; iz < macro_->nz(); ++iz) {
        for (core::Index iy = 0; iy < macro_->ny(); ++iy) {
            for (core::Index ix = 0; ix < macro_->nx(); ++ix) {
                core::Index idx = domain::BlockDomain::coord_to_index_static(
                    ix, iy, iz, macro_->nx(), macro_->ny());
                core::real_t Rxx = Ruu_[idx] * inv_n;
                core::real_t Ryy = Rvv_[idx] * inv_n;
                core::real_t Rzz = Rww_[idx] * inv_n;
                core::real_t Rxy = Ruv_[idx] * inv_n;
                core::real_t Rxz = Ruw_[idx] * inv_n;
                core::real_t Ryz = Rvw_[idx] * inv_n;
                core::real_t k = 0.5 * (Rxx + Ryy + Rzz);

                out << ix << "," << iy << "," << iz << ","
                    << Rxx << "," << Ryy << "," << Rzz << ","
                    << Rxy << "," << Rxz << "," << Ryz << ","
                    << k << "\n";
            }
        }
    }
}

void TimeAveragedField::write_mean_density() const {
    if (prefix_.empty() || !macro_) return;
    constexpr core::real_t cs_sq = 1.0 / 3.0;
    std::string fname = prefix_ + "mean_density.csv";
    std::ofstream out(fname);
    if (!out.is_open()) return;

    out << "x,y,z,rho,p\n";
    for (core::Index iz = 0; iz < macro_->nz(); ++iz) {
        for (core::Index iy = 0; iy < macro_->ny(); ++iy) {
            for (core::Index ix = 0; ix < macro_->nx(); ++ix) {
                core::Index idx = domain::BlockDomain::coord_to_index_static(
                    ix, iy, iz, macro_->nx(), macro_->ny());
                out << ix << "," << iy << "," << iz << ","
                    << mean_rho_[idx] << ","
                    << cs_sq * mean_rho_[idx] << "\n";
            }
        }
    }
}

} // namespace opencal::observers
