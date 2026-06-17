#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/pipeline/observer_factory_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <vector>
#include <string>

namespace opencal::observers {

template <typename Lattice>
class MomentumExchangeForce : public CsvTimeSeriesObserver {
public:
    MomentumExchangeForce() = default;

    /// Legacy constructor — kept for backward compatibility.
    MomentumExchangeForce(const domain::PdfView<Lattice>& pdfs,
                          std::vector<core::Index> boundary_indices,
                          core::Index interval,
                          const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval,
                                {"ForceX", "ForceY", "ForceZ"}),
          pdfs_(&pdfs), boundary_indices_(std::move(boundary_indices))
    {}

    /// Two-phase init: extracts PdfView, boundary_indices, interval, output_path from args.
    void configure(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval,
                      {"ForceX", "ForceY", "ForceZ"});

        if (!args.sim.distributions.empty())
            pdfs_ = &args.sim.distributions[0].pdf_view<Lattice>();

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
        core::Vector<core::real_t, 3> force;

        for (core::Index idx : boundary_indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t f_in  = pdfs_->f(idx, i, parity);
                core::real_t f_out = pdfs_->f(idx, Lattice::opp[i], parity);
                core::real_t diff = f_in + f_out;

                for (int d = 0; d < Lattice::D; ++d)
                    force[d] += diff * static_cast<core::real_t>(Lattice::c[i][d]);
            }
        }

        force = communication::global_sum_vec(force);
        return {force[0], force[1], force[2]};
    }

private:
    const domain::PdfView<Lattice>* pdfs_ = nullptr;
    std::vector<core::Index> boundary_indices_;
};

/// Backward compatibility alias.
template <typename Lattice>
using DragForce = MomentumExchangeForce<Lattice>;

} // namespace opencal::observers
