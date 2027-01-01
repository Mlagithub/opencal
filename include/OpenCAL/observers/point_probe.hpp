#pragma once

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>

#include <optional>
#include <string>
#include <vector>

namespace opencal::observers
{

    /**
     * @brief Probes macroscopic values at a single grid node and writes to CSV.
     *
     * The node is addressed either by global lattice coordinates (`x`, `y`, `z`)
     * or by the global flat `probe_idx`.  Both forms are validated at configuration
     * time: probing a node that does not exist cannot be detected during the run
     * without producing a meaningless series.
     *
     * 多块时只有真正拥有该点的块会采样，其余块（或 rank）不写这一行。
     */
    class PointProbe : public CsvTimeSeriesObserver
    {
      public:
        PointProbe() = default;

        void configure_impl(const pipeline::ObserverFactoryArgs &args) override;

        core::Index probe_index() const
        {
            return probe_idx_;
        }

        core::SamplingRequest sampling_request() const override;

      protected:
        std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

        void write_rows(core::Index step, int parity) const override;

      private:
        std::vector<SampleTarget> targets_;
        /// 命中该点的块；为空表示该点不在本 rank 的块里，没有本步的行。
        const SampleTarget *target_ = nullptr;
        core::Index probe_idx_ = 0;
    };

} // namespace opencal::observers

// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::PointProbe, "PointProbe",
                          point_probe);
