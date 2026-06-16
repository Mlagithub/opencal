#pragma once
 
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/constants.hpp>
#include <vector>
#include <string>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
 
namespace opencal::observers {

/**
 * @brief Computes aerodynamic force coefficients Cd, Cl, Cs from MEM force.
 *
 * Projects the total force vector (from MomentumExchangeForce) onto the
 * flow-aligned coordinate system:
 *   Cd = F · flow_dir / q      (drag coefficient)
 *   Cl = |F - Cd*flow_dir| / q (lift coefficient, magnitude)
 *   Cs = F_z / q              (side-force coefficient, 3D only)
 *
 * where q = 0.5 * ρ₀ * U_ref² * A_ref is the dynamic pressure.
 *
 * Output CSV: Step, ForceX, ForceY, ForceZ, Cd, Cl, Cs
 */
template <typename Lattice>
class ForceCoefficients : public CsvTimeSeriesObserver {
public:
    /**
     * @param pdfs              PdfView (read-only).
     * @param boundary_indices  Boundary nodes for MEM integration.
     * @param interval          Sample every N steps.
     * @param filepath          Output CSV.
     * @param flow_dir          Unit vector in the flow direction (for Cd projection).
     * @param ref_area          Reference area (A_ref) for normalization.
     * @param ref_velocity      Reference velocity (U_ref, lattice units).
     */
    ForceCoefficients(const domain::PdfView<Lattice>& pdfs,
                      std::vector<core::Index> boundary_indices,
                      core::Index interval,
                      const std::string& filepath,
                      const core::Vector<core::real_t, Lattice::D>& flow_dir,
                      core::real_t ref_area,
                      core::real_t ref_velocity)
        : CsvTimeSeriesObserver(filepath, interval,
                                {"ForceX","ForceY","ForceZ","Cd","Cl","Cs"}),
          pdfs_(pdfs), boundary_indices_(std::move(boundary_indices)),
          flow_dir_(flow_dir), q_(0.5 * core::RHO_0 * ref_velocity * ref_velocity * ref_area)
    {}

    explicit ForceCoefficients(const core::ForceCoefficientsConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval,
                                {"ForceX","ForceY","ForceZ","Cd","Cl","Cs"}),
          pdfs_(*static_cast<const domain::PdfView<Lattice>*>(cfg.pdfs)),
          boundary_indices_(cfg.boundary_indices),
          q_(0.5 * core::RHO_0 * cfg.ref_vel * cfg.ref_vel * cfg.ref_area)
    {
        for (int i = 0; i < Lattice::D; ++i) {
            flow_dir_[i] = cfg.flow_dir[i];
        }
    }

    /// Factory constructor (matches IObserver ComponentFactory signature)
    /// Uses dynamic_cast for safety: throws std::bad_cast if the runtime type
    /// is not actually ForceCoefficientsConfig, preventing the silent UB that
    /// occurs when a bare ObserverConfig is accidentally passed.
    explicit ForceCoefficients(const core::ObserverConfig& base)
        : ForceCoefficients(dynamic_cast<const core::ForceCoefficientsConfig&>(base))
    {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int parity) const override {
        // Compute total force via MEM
        core::Vector<core::real_t, 3> F;
        for (core::Index idx : boundary_indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t f_in  = pdfs_.f(idx, i, parity);
                core::real_t f_out = pdfs_.f(idx, Lattice::opp[i], parity);
                core::real_t diff = f_in + f_out;
                for (int d = 0; d < Lattice::D; ++d)
                    F[d] += diff * static_cast<core::real_t>(Lattice::c[i][d]);
            }
        }

        // Global reduction of force vector
        F = communication::global_sum_vec(F);

        // Project onto flow-aligned coordinates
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
    const domain::PdfView<Lattice>& pdfs_;
    std::vector<core::Index> boundary_indices_;
    core::Vector<core::real_t, Lattice::D> flow_dir_;
    core::real_t q_;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IObserver, ForceCoefficients, core::lattice::D2Q5,
                 (const core::ObserverConfig&),
                 "ForceCoefficients", fc_d2q5);
OPENCAL_REGISTER(core::IObserver, ForceCoefficients, core::lattice::D2Q9,
                 (const core::ObserverConfig&),
                 "ForceCoefficients", fc_d2q9);
OPENCAL_REGISTER(core::IObserver, ForceCoefficients, core::lattice::D3Q7,
                 (const core::ObserverConfig&),
                 "ForceCoefficients", fc_d3q7);
OPENCAL_REGISTER(core::IObserver, ForceCoefficients, core::lattice::D3Q19,
                 (const core::ObserverConfig&),
                 "ForceCoefficients", fc_d3q19);
OPENCAL_REGISTER(core::IObserver, ForceCoefficients, core::lattice::D3Q27,
                 (const core::ObserverConfig&),
                 "ForceCoefficients", fc_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::observers
