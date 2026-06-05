#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <vector>
#include <string>
#include <cmath>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/**
 * @brief Monitors total enstrophy ℰ = ½∫|ω|² dV.
 *
 * For 2D: ω = ∂v/∂x - ∂u/∂y. Computed via central differences.
 * For Taylor-Green vortex, ℰ decays as exp(-4νk²t).
 *
 * Output CSV: Step, Enstrophy
 */
class Enstrophy : public CsvTimeSeriesObserver {
public:
    Enstrophy(const domain::MacroField& macro,
              core::Index Nx, core::Index Ny,
              core::Index interval, const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, {"Enstrophy"}),
          macro_(macro), Nx_(Nx), Ny_(Ny)
    {}

    explicit Enstrophy(const core::EnstrophyConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval, {"Enstrophy"}),
          macro_(*cfg.macro), Nx_(cfg.Nx), Ny_(cfg.Ny)
    {}

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("Enstrophy", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::EnstrophyConfig&>(base);
                return std::make_unique<Enstrophy>(cfg);
            });
    }();

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override {
        core::real_t ens = 0.0;
        for (core::Index y = 1; y < Ny_ - 1; ++y) {
            for (core::Index x = 1; x < Nx_ - 1; ++x) {
                core::Index i = y * Nx_ + x;
                core::Index ip = y * Nx_ + (x + 1);
                core::Index im = y * Nx_ + (x - 1);
                core::Index jp = (y + 1) * Nx_ + x;
                core::Index jm = (y - 1) * Nx_ + x;

                core::real_t dvdx = (macro_.uy(ip) - macro_.uy(im)) * 0.5;
                core::real_t dudy = (macro_.ux(jp) - macro_.ux(jm)) * 0.5;
                core::real_t w = dvdx - dudy;
                ens += 0.5 * w * w;
            }
        }
        return {ens};
    }

private:
    const domain::MacroField& macro_;
    core::Index Nx_, Ny_;
};

} // namespace opencal::observers
