#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <vector>
#include <string>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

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
     * @param pdfs              PdfField (read-only).
     * @param boundary_indices  List of boundary node indices for MEM integration.
     * @param interval          Sample every N steps.
     * @param filepath          Output CSV path.
     */
    MomentumExchangeForce(const domain::PdfField<Lattice>& pdfs,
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
          pdfs_(*static_cast<const domain::PdfField<Lattice>*>(cfg.pdfs)), 
          boundary_indices_(cfg.boundary_indices)
    {}

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("MomentumExchangeForce", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::MomentumExchangeConfig&>(base);
                return std::make_unique<MomentumExchangeForce>(cfg);
            });
    }();

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int parity) const override {
        core::Vector<core::real_t, 3> force;

        for (core::Index idx : boundary_indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t f_in  = pdfs_.f(idx, i, parity);
                core::real_t f_out = pdfs_.f(idx, Lattice::opp[i], parity);
                core::real_t diff = f_in + f_out;  // Ladd (1994) convention

                force[0] += diff * static_cast<core::real_t>(Lattice::cx[i]);
                force[1] += diff * static_cast<core::real_t>(Lattice::cy[i]);
                if constexpr (Lattice::D >= 3) {
                    force[2] += diff * static_cast<core::real_t>(Lattice::cz[i]);
                }
            }
        }

        return {force[0], force[1], force[2]};
    }

private:
    const domain::PdfField<Lattice>& pdfs_;
    std::vector<core::Index> boundary_indices_;
};

/// Backward compatibility alias.
template <typename Lattice>
using DragForce = MomentumExchangeForce<Lattice>;

} // namespace opencal::observers
