#pragma once

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>

#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace opencal::observers
{

    /// Enstrophy 0.5 * sum |omega|^2 over interior nodes, in lattice units.
    ///
    /// A single-layer field is treated as two-dimensional: its z derivatives are
    /// zero, so only the out-of-plane vorticity contributes.
    core::real_t enstrophy_of(const domain::MacroFieldView &macro);

    /// 一块上要参与差分的节点窗口，闭开区间 [x0,x1) 等。
    struct EnstrophyRange
    {
        core::Index x0 = 0, x1 = 0;
        core::Index y0 = 0, y1 = 0;
        core::Index z0 = 0, z1 = 0;
    };

    /// 一块视图上的求和，不含跨 rank 归约：逐块累加后才能只归约一次。
    ///
    /// 窗口必须由调用方给出：物理面要跳过最外一格（那一侧的邻居在域外），
    /// 而块与块之间的内部边界不能跳过——那一格在全局域里是内部节点，它的
    /// 邻居就在本块的 halo 里。
    core::real_t enstrophy_sum(const domain::MacroFieldView &macro, const EnstrophyRange &range);

    /// 单视图上的同一求和，按“四周各退一格”的整域口径。
    core::real_t enstrophy_sum(const domain::MacroFieldView &macro);

    /**
     * @brief Monitors total enstrophy E = 1/2 * integral(|omega|^2) dV.
     *
     * Output CSV: Step, Enstrophy
     */
    class Enstrophy : public CsvTimeSeriesObserver
    {
      public:
        Enstrophy() = default;

        void configure_impl(const pipeline::ObserverFactoryArgs &args) override
        {
            configure_csv(std::string(args.output_path), args.interval, {"Enstrophy"});
            targets_ = make_sample_targets(args.sim, args.services);
        }

      protected:
        std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

      private:
        std::vector<SampleTarget> targets_;
    };

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::Enstrophy, "Enstrophy",
                          enstrophy);
