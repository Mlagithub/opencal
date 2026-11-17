#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/pipeline/observer_factory_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <vector>
#include <string>

namespace opencal::observers {

template <typename Lattice>
class ForceCoefficients : public CsvTimeSeriesObserver {
public:
    ForceCoefficients() = default;

    /// Legacy constructor — kept for backward compatibility.
    ForceCoefficients(const domain::PdfView<Lattice>& pdfs,
                      std::vector<core::Index> boundary_indices,
                      core::Index interval,
                      const std::string& filepath,
                      const core::Vector<core::real_t, Lattice::D>& flow_dir,
                      core::real_t ref_area,
                      core::real_t ref_velocity)
        : CsvTimeSeriesObserver(filepath, interval,
                                {"ForceX","ForceY","ForceZ","Cd","Cl","Cs"}),
          pdfs_(&pdfs), boundary_indices_(std::move(boundary_indices)),
          flow_dir_(flow_dir), q_(0.5 * core::RHO_0 * ref_velocity * ref_velocity * ref_area)
    {}

    /// Two-phase init: extracts PdfView, boundary_indices, flow_dir, ref params from args.
    void configure(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval,
                      {"ForceX","ForceY","ForceZ","Cd","Cl","Cs"});

        if (!args.sim.distributions.empty())
            pdfs_ = &args.sim.distributions[0].pdf_view<Lattice>();

        core::real_t ref_vel = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "ref_velocity", 1.0));
        core::real_t ref_area = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "ref_area", 1.0));
        q_ = 0.5 * core::RHO_0 * ref_vel * ref_vel * ref_area;

        core::real_t flow_dir_x = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "flow_dir_x", 1.0));
        core::real_t flow_dir_y = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "flow_dir_y", 0.0));
        core::real_t flow_dir_z = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "flow_dir_z", 0.0));
        if constexpr (Lattice::D >= 1) flow_dir_[0] = flow_dir_x;
        if constexpr (Lattice::D >= 2) flow_dir_[1] = flow_dir_y;
        if constexpr (Lattice::D >= 3) flow_dir_[2] = flow_dir_z;

        // Collect boundary indices from BounceBack zones
        boundary_indices_.clear();
        for (const auto &zd : args.prep.zones) {
            if (zd.boundary_kind == "BounceBack") {
                auto indices = args.idx_lists.get_nodes(zd.flag_type);
                boundary_indices_.insert(boundary_indices_.end(),
                                         indices.begin(), indices.end());
            }
        }
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int parity) const override {
        core::Vector<core::real_t, 3> F;
        for (core::Index idx : boundary_indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t f_in  = pdfs_->f(idx, i, parity);
                core::real_t f_out = pdfs_->f(idx, Lattice::opp[i], parity);
                core::real_t diff = f_in + f_out;
                for (int d = 0; d < Lattice::D; ++d)
                    F[d] += diff * static_cast<core::real_t>(Lattice::c[i][d]);
            }
        }

        F = communication::global_sum_vec(F);

        core::real_t fd = F[0] * flow_dir_[0] + F[1] * flow_dir_[1];
        core::real_t cl_mag = std::sqrt(
            (F[0] - fd * flow_dir_[0]) * (F[0] - fd * flow_dir_[0]) +
            (F[1] - fd * flow_dir_[1]) * (F[1] - fd * flow_dir_[1]));

        core::real_t Cd = fd / q_;
        core::real_t Cl = cl_mag / q_;
        core::real_t Cs = F[2] / q_;

        return {F[0], F[1], F[2], Cd, Cl, Cs};
    }

private:
    const domain::PdfView<Lattice>* pdfs_ = nullptr;
    std::vector<core::Index> boundary_indices_;
    core::Vector<core::real_t, Lattice::D> flow_dir_{};
    core::real_t q_ = 1.0;
};

} // namespace opencal::observers
