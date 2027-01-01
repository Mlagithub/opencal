#pragma once

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/probe_geometry.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace opencal::observers
{

    /**
     * @brief Samples macroscopic values along a grid-aligned segment.
     *
     * One CSV row per node and sample step, columns:
     * Step, X, Y, Z, rho, ux, uy, uz — the layout downstream profile extraction
     * reads.  Line coordinates are global lattice indices; a line crossing several
     * blocks on this rank is emitted in axis order.
     */
    class LineProbe : public CsvTimeSeriesObserver
    {
      public:
        LineProbe() = default;

        void configure_impl(const pipeline::ObserverFactoryArgs &args) override;

        core::Index num_line_nodes() const
        {
            return samples_.size();
        }

        core::SamplingRequest sampling_request() const override;

      protected:
        /// Flat (rho, ux, uy) triples in line order.
        std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

        void write_rows(core::Index step, int parity) const override;

      private:
        /// 一个采样点：命中块、块内下标，以及轴上全局坐标（用于跨块排序）。
        struct LineSample
        {
            std::size_t target = 0;
            core::Index node = 0;
            int coord = 0;
        };

        std::vector<SampleTarget> targets_;
        std::vector<LineSample> samples_;
    };

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::LineProbe, "LineProbe",
                          line_probe);
