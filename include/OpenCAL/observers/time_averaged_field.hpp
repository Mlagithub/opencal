#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/**
 * @brief Time-averaged field observer for RANS statistics.
 *
 * Accumulates first and second moments of velocity and density over
 * a user-specified averaging window, producing the following statistics:
 *
 *   - Mean velocity:           ū_α = ⟨u_α⟩
 *   - Mean density:            ρ̄   = ⟨ρ⟩
 *   - Reynolds stresses:       R_{αβ} = ⟨u'_α u'_β⟩ = ⟨u_α u_β⟩ - ū_α ū_β
 *   - Turbulent kinetic energy: k = (1/2) R_{αα}
 *   - Mean pressure:           p̄ = cs² ρ̄
 *
 * The observer runs online (no post-processing needed): it samples the
 * field at each observation step and maintains running moments. At the
 * end of the simulation, it writes the full time-averaged fields as CSV
 * and/or calls a user-provided callback.
 *
 * Note: this observer writes separate output files (not CsvTimeSeries)
 * because the output is a spatial field, not a time series. It implements
 * IObserver directly rather than inheriting CsvTimeSeriesObserver.
 *
 * Usage:
 * @code
 *   TimeAveragedField avg(macro, Nx, Ny, Nz, 100, 500, "stats/");
 *   // Starts averaging after step 500, samples every 100 steps
 *   builder.with_periodic_observer(
 *       std::make_shared<TimeAveragedField>(avg), 100);
 * @endcode
 *
 * Output files (written on destruction or manual finalize()):
 *   - prefix_mean_velocity.csv:  x, y, z, ux, uy, uz
 *   - prefix_reynolds_stress.csv: x, y, z, Rxx, Ryy, Rzz, Rxy, Rxz, Ryz, k
 *   - prefix_mean_density.csv:   x, y, z, rho, p
 */
class TimeAveragedField : public CsvTimeSeriesObserver {
public:
    /**
     * @param macro      Macroscopic field (read-only).
     * @param Nx,Ny,Nz   Grid dimensions.
     * @param interval   Sampling interval (process every N steps).
     * @param start_step Step at which to begin averaging.
     * @param filepath   Output CSV path (for time series of k, max u, etc.).
     * @param prefix     Prefix for spatial field output files.
     */
    TimeAveragedField(const domain::MacroField& macro,
                      core::Index Nx, core::Index Ny, core::Index Nz,
                      core::Index interval,
                      core::Index start_step,
                      const std::string& filepath,
                      const std::string& prefix = "")
        : CsvTimeSeriesObserver(filepath, interval,
                                {"MeanK", "MaxReynoldsStress", "SampleCount"}),
          macro_(macro),
          Nx_(Nx), Ny_(Ny), Nz_(Nz != 0 ? Nz : 1),
          start_step_(start_step),
          prefix_(prefix)
    {
        num_nodes_ = Nx_ * Ny_ * Nz_;
        allocate_accumulators();
    }

    explicit TimeAveragedField(const core::TimeAveragedFieldConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval,
                                {"MeanK", "MaxReynoldsStress", "SampleCount"}),
          macro_(*cfg.macro),
          Nx_(cfg.Nx), Ny_(cfg.Ny), Nz_(cfg.Nz != 0 ? cfg.Nz : 1),
          start_step_(cfg.start_step),
          prefix_("") // Assuming prefix can be handled or output_path is sufficient for prefix? Wait, TimeAveragedField uses prefix_ for outputting multiple files. output_path is the CSV file. If prefix is not in config, we can extract prefix from output_path.
    {
        // Extract prefix from output_path (e.g. "out/stats.csv" -> "out/stats_")
        auto pos = cfg.output_path.find_last_of('.');
        if (pos != std::string::npos) {
            prefix_ = cfg.output_path.substr(0, pos) + "_";
        } else {
            prefix_ = cfg.output_path + "_";
        }

        num_nodes_ = Nx_ * Ny_ * Nz_;
        allocate_accumulators();
    }

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("TimeAveragedField", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::TimeAveragedFieldConfig&>(base);
                return std::make_unique<TimeAveragedField>(cfg);
            });
    }();

    ~TimeAveragedField() override {
        finalize();
    }

    /**
     * @brief Manually trigger writing of spatial field outputs.
     *
     * Called automatically on destruction. Can also be called
     * explicitly to write partial results mid-simulation.
     */
    void finalize() const {
        if (sample_count_ == 0) return;
        write_mean_velocity();
        write_reynolds_stress();
        write_mean_density();
    }

    /// Number of samples taken so far.
    core::Index sample_count() const { return sample_count_; }

protected:
    std::vector<core::real_t> compute(core::Index step, int /*parity*/) const override {
        // Only start averaging after start_step_
        if (step < start_step_) {
            return {0.0, 0.0, 0.0};
        }

        ++sample_count_;
        core::real_t inv_n = 1.0 / static_cast<core::real_t>(sample_count_);

        core::real_t total_k = 0.0;
        core::real_t max_R = 0.0;

        for (core::Index idx = 0; idx < num_nodes_; ++idx) {
            core::real_t rho = macro_.rho(idx);
            core::real_t ux = macro_.ux(idx);
            core::real_t uy = macro_.uy(idx);
            core::real_t uz = macro_.uz(idx);

            // Update running mean: ū_new = ū_old + (u - ū_old) / n
            // Equivalent to Welford's online algorithm
            core::real_t delta_ux = ux - mean_ux_[idx];
            core::real_t delta_uy = uy - mean_uy_[idx];
            core::real_t delta_uz = uz - mean_uz_[idx];
            core::real_t delta_rho = rho - mean_rho_[idx];

            mean_ux_[idx]  += delta_ux  * inv_n;
            mean_uy_[idx]  += delta_uy  * inv_n;
            mean_uz_[idx]  += delta_uz  * inv_n;
            mean_rho_[idx] += delta_rho * inv_n;

            // Update M2 for Reynolds stresses (Welford's parallel algorithm)
            // M2_new = M2_old + (u - ū_old) * (u - ū_new)
            core::real_t delta_ux_new = ux - mean_ux_[idx];
            core::real_t delta_uy_new = uy - mean_uy_[idx];
            core::real_t delta_uz_new = uz - mean_uz_[idx];

            Ruu_[idx] += delta_ux * delta_ux_new;
            Rvv_[idx] += delta_uy * delta_uy_new;
            Rww_[idx] += delta_uz * delta_uz_new;
            Ruv_[idx] += delta_ux * delta_uy_new;
            Ruw_[idx] += delta_ux * delta_uz_new;
            Rvw_[idx] += delta_uy * delta_uz_new;

            // Compute current estimate of turbulent kinetic energy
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

private:
    void allocate_accumulators() {
        mean_ux_.resize(num_nodes_, 0.0);
        mean_uy_.resize(num_nodes_, 0.0);
        mean_uz_.resize(num_nodes_, 0.0);
        mean_rho_.resize(num_nodes_, 0.0);

        // Reynolds stress accumulator (sum of squares, M2)
        Ruu_.resize(num_nodes_, 0.0);
        Rvv_.resize(num_nodes_, 0.0);
        Rww_.resize(num_nodes_, 0.0);
        Ruv_.resize(num_nodes_, 0.0);
        Ruw_.resize(num_nodes_, 0.0);
        Rvw_.resize(num_nodes_, 0.0);
    }

    void write_mean_velocity() const {
        if (prefix_.empty()) return;
        std::string fname = prefix_ + "mean_velocity.csv";
        std::ofstream out(fname);
        if (!out.is_open()) return;

        out << "x,y,z,ux,uy,uz\n";
        for (core::Index iz = 0; iz < Nz_; ++iz) {
            for (core::Index iy = 0; iy < Ny_; ++iy) {
                for (core::Index ix = 0; ix < Nx_; ++ix) {
                    core::Index idx = iz * Nx_ * Ny_ + iy * Nx_ + ix;
                    out << ix << "," << iy << "," << iz << ","
                        << mean_ux_[idx] << "," << mean_uy_[idx] << ","
                        << mean_uz_[idx] << "\n";
                }
            }
        }
    }

    void write_reynolds_stress() const {
        if (prefix_.empty()) return;
        std::string fname = prefix_ + "reynolds_stress.csv";
        std::ofstream out(fname);
        if (!out.is_open()) return;

        core::real_t n = static_cast<core::real_t>(sample_count_);
        core::real_t inv_n = (n > 1) ? (1.0 / (n - 1.0)) : 0.0;

        out << "x,y,z,Rxx,Ryy,Rzz,Rxy,Rxz,Ryz,k\n";
        for (core::Index iz = 0; iz < Nz_; ++iz) {
            for (core::Index iy = 0; iy < Ny_; ++iy) {
                for (core::Index ix = 0; ix < Nx_; ++ix) {
                    core::Index idx = iz * Nx_ * Ny_ + iy * Nx_ + ix;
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

    void write_mean_density() const {
        if (prefix_.empty()) return;
        constexpr core::real_t cs_sq = 1.0 / 3.0;
        std::string fname = prefix_ + "mean_density.csv";
        std::ofstream out(fname);
        if (!out.is_open()) return;

        out << "x,y,z,rho,p\n";
        for (core::Index iz = 0; iz < Nz_; ++iz) {
            for (core::Index iy = 0; iy < Ny_; ++iy) {
                for (core::Index ix = 0; ix < Nx_; ++ix) {
                    core::Index idx = iz * Nx_ * Ny_ + iy * Nx_ + ix;
                    out << ix << "," << iy << "," << iz << ","
                        << mean_rho_[idx] << ","
                        << cs_sq * mean_rho_[idx] << "\n";
                }
            }
        }
    }

    const domain::MacroField& macro_;
    core::Index Nx_, Ny_, Nz_, num_nodes_;
    core::Index start_step_;
    std::string prefix_;

    // Running means
    mutable std::vector<core::real_t> mean_ux_, mean_uy_, mean_uz_, mean_rho_;

    // Reynolds stress accumulators (M2 = Σ (x_i - x̄)(y_i - ȳ))
    mutable std::vector<core::real_t> Ruu_, Rvv_, Rww_, Ruv_, Ruw_, Rvw_;

    mutable core::Index sample_count_ = 0;
};

} // namespace opencal::observers
