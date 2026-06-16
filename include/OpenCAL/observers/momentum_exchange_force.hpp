#pragma once
 
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <vector>
#include <string>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
 
namespace opencal::observers {

/**
 * @brief Observer that computes aerodynamic force on solid boundaries
 *        using the Momentum Exchange Method (MEM).
 *
 * Based on Ladd (1994), "Numerical simulations of particulate suspensions
 * via a discretized Boltzmann equation. Part I. Theoretical foundation."
 * Journal of Fluid Mechanics, 271:285–309.
 *
 * In Pull scheme, the force contribution from a boundary node at idx and
 * direction i is:
 *   F += (f_in + f_out) * e_i
 * where f_in = pdfs.f(idx, i, parity) and f_out = pdfs.f(idx, opp[i], parity).
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class MomentumExchangeForce : public CsvTimeSeriesObserver {
public:
    /**
     * @param pdfs              PdfView (read-only).
     * @param boundary_indices  List of boundary node indices for MEM integration.
     * @param interval          Sample every N steps.
     * @param filepath          Output CSV path.
     */
    MomentumExchangeForce(const domain::PdfView<Lattice>& pdfs,
                          std::vector<core::Index> boundary_indices,
                          core::Index interval,
                          const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval,
                                {"ForceX", "ForceY", "ForceZ"}),
          pdfs_(pdfs), boundary_indices_(std::move(boundary_indices))
    {}

    explicit MomentumExchangeForce(const core::MomentumExchangeConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval,
                                {"ForceX", "ForceY", "ForceZ"}),
          pdfs_(*static_cast<const domain::PdfView<Lattice>*>(cfg.pdfs)),
          boundary_indices_(cfg.boundary_indices)
    {}

    /// Factory constructor (matches IObserver ComponentFactory signature)
    /// Uses dynamic_cast for safety: throws std::bad_cast if the runtime type
    /// is not actually MomentumExchangeConfig, preventing the silent UB that
    /// occurs when a bare ObserverConfig is accidentally passed.
    explicit MomentumExchangeForce(const core::ObserverConfig& base)
        : MomentumExchangeForce(dynamic_cast<const core::MomentumExchangeConfig&>(base))
    {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int parity) const override {
        core::Vector<core::real_t, 3> force;

        for (core::Index idx : boundary_indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t f_in  = pdfs_.f(idx, i, parity);
                core::real_t f_out = pdfs_.f(idx, Lattice::opp[i], parity);
                core::real_t diff = f_in + f_out;  // Ladd (1994) convention

                for (int d = 0; d < Lattice::D; ++d)
                    force[d] += diff * static_cast<core::real_t>(Lattice::c[i][d]);
            }
        }

        force = communication::global_sum_vec(force);
        return {force[0], force[1], force[2]};
    }

private:
    const domain::PdfView<Lattice>& pdfs_;
    std::vector<core::Index> boundary_indices_;
};

/// Backward compatibility alias.
template <typename Lattice>
using DragForce = MomentumExchangeForce<Lattice>;

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IObserver, MomentumExchangeForce, core::lattice::D2Q5,
                 (const core::ObserverConfig&),
                 "MomentumExchangeForce", memf_d2q5);
OPENCAL_REGISTER(core::IObserver, MomentumExchangeForce, core::lattice::D2Q9,
                 (const core::ObserverConfig&),
                 "MomentumExchangeForce", memf_d2q9);
OPENCAL_REGISTER(core::IObserver, MomentumExchangeForce, core::lattice::D3Q7,
                 (const core::ObserverConfig&),
                 "MomentumExchangeForce", memf_d3q7);
OPENCAL_REGISTER(core::IObserver, MomentumExchangeForce, core::lattice::D3Q19,
                 (const core::ObserverConfig&),
                 "MomentumExchangeForce", memf_d3q19);
OPENCAL_REGISTER(core::IObserver, MomentumExchangeForce, core::lattice::D3Q27,
                 (const core::ObserverConfig&),
                 "MomentumExchangeForce", memf_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::observers
