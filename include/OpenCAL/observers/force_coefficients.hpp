#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/constants.hpp>
#include <vector>
#include <string>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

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
     * @param pdfs              PdfField (read-only).
     * @param boundary_indices  Boundary nodes for MEM integration.
     * @param interval          Sample every N steps.
     * @param filepath          Output CSV.
     * @param flow_dir          Unit vector in the flow direction (for Cd projection).
     * @param ref_area          Reference area (A_ref) for normalization.
     * @param ref_velocity      Reference velocity (U_ref, lattice units).
     */
    ForceCoefficients(const domain::PdfField<Lattice>& pdfs,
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
          pdfs_(*static_cast<const domain::PdfField<Lattice>*>(cfg.pdfs)),
          boundary_indices_(cfg.boundary_indices),
          q_(0.5 * core::RHO_0 * cfg.ref_vel * cfg.ref_vel * cfg.ref_area)
    {
        for (int i = 0; i < Lattice::D; ++i) {
            flow_dir_[i] = cfg.flow_dir[i];
        }
    }

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("ForceCoefficients", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::ForceCoefficientsConfig&>(base);
                return std::make_unique<ForceCoefficients>(cfg);
            });
    }();

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int parity) const override {
        // Compute total force via MEM
        core::Vector<core::real_t, 3> F;
        for (core::Index idx : boundary_indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t f_in  = pdfs_.f(idx, i, parity);
                core::real_t f_out = pdfs_.f(idx, Lattice::opp[i], parity);
                core::real_t diff = f_in + f_out;
                F[0] += diff * static_cast<core::real_t>(Lattice::cx[i]);
                F[1] += diff * static_cast<core::real_t>(Lattice::cy[i]);
                if constexpr (Lattice::D >= 3)
                    F[2] += diff * static_cast<core::real_t>(Lattice::cz[i]);
            }
        }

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
    const domain::PdfField<Lattice>& pdfs_;
    std::vector<core::Index> boundary_indices_;
    core::Vector<core::real_t, Lattice::D> flow_dir_;
    core::real_t q_;
};

} // namespace opencal::observers
